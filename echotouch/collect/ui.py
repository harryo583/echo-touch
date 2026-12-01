"""Full-screen prompting UI for a gesture block (PyQt6).

Flow: intro → calibration (~16 s) → trials [countdown → GO → rest + live QC] → summary.
Keys (ignored during GO, so a "type a few words" trial can't trigger them):
  SPACE start / close   R redo last trial   P pause/resume   ESC ×2 end block early
"""

from __future__ import annotations

import random
import threading
import time

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication, QLabel, QProgressBar, QVBoxLayout, QWidget

from echotouch.collect.block import BlockSession

BG = "#101418"
FG = "#e8edf2"
MUTED = "#8a96a3"
GO = "#3ddc84"
WARN = "#ffb347"

_CONTROL_KEYS = {
    Qt.Key.Key_Space: "space",
    Qt.Key.Key_R: "r",
    Qt.Key.Key_P: "p",
    Qt.Key.Key_Escape: "escape",
}


def fix_height(lab: QLabel, px: int) -> QLabel:
    """Pin a label's geometry so changing its text never triggers a relayout.

    Word-wrapped labels report a height that depends on their width; when text and font
    change several times a second, nested layouts can ping-pong between sizes. Each step
    calls back into Python, starving the audio thread of the GIL (seen as an audio stall).
    """
    from PyQt6.QtWidgets import QSizePolicy

    lab.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    lab.setFixedHeight(px)
    return lab


def _label(size: int, color: str = FG, bold: bool = False) -> QLabel:
    lab = QLabel("")
    f = QFont()
    f.setPointSize(size)
    f.setBold(bold)
    lab.setFont(f)
    lab.setStyleSheet(f"color: {color};")
    lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lab.setWordWrap(True)
    return lab


class BlockWindow(QWidget):
    def __init__(self, block: BlockSession, header: str, auto: bool = False, on_done=None, parent=None):
        """on_done(status): when set, the window is embedded (e.g. in the session wizard):
        instead of closing at the end it calls on_done with complete/aborted/error."""
        super().__init__(parent)
        self.on_done = on_done
        self.final_status: str | None = None
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.block = block
        self.header_text = header
        self.auto = auto
        self.timing = block.timing
        pad = block.collect_cfg["qc"]["window_pad_s"]
        self.feedback_at = pad + 0.15
        self.rest_s = max(self.timing["rest_s"], self.feedback_at + 0.3)
        self.queue = [dict(t) for t in block.trials]
        self.total = len(self.queue)
        self.done = 0
        self.current: dict | None = None
        self.last: dict | None = None
        self.phase = "intro"
        self.token = 0
        self.pause_requested = False
        self.esc_armed_at = 0.0
        self.redo_seq = 0
        self.rng = random.Random()
        self.cal_status: dict = {}

        self.setWindowTitle("EchoTouch data collection")
        self.setStyleSheet(f"background: {BG};")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(60, 40, 60, 40)
        self.header = _label(16, MUTED)
        self.title = _label(64, FG, bold=True)
        self.instr = _label(26)
        self.hint = _label(22, MUTED)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(14)
        self.bar.setStyleSheet(
            f"QProgressBar {{ background: #243039; border: none; border-radius: 7px; }}"
            f"QProgressBar::chunk {{ background: {GO}; border-radius: 7px; }}"
        )
        self.feedback = _label(22, MUTED)
        self.footer = _label(14, MUTED)
        lay.addWidget(self.header)
        lay.addStretch(2)
        lay.addWidget(self.title)
        lay.addSpacing(20)
        lay.addWidget(self.instr)
        lay.addSpacing(10)
        lay.addWidget(self.hint)
        lay.addSpacing(30)
        lay.addWidget(self.bar)
        lay.addSpacing(20)
        lay.addWidget(self.feedback)
        lay.addStretch(3)
        lay.addWidget(self.footer)
        self.bar.hide()

        self._bar_timer = QTimer(self)
        self._bar_timer.timeout.connect(self._tick_bar)
        self._go_t0 = 0.0
        self._show_intro()
        if auto:
            QTimer.singleShot(300, self._start)

    # ---- helpers ------------------------------------------------------------------------
    def _set(self, title="", instr="", hint="", feedback=None, footer=None, title_color=FG):
        self.title.setText(title)
        self.title.setStyleSheet(f"color: {title_color};")
        self.instr.setText(instr)
        self.hint.setText(hint)
        if feedback is not None:
            self.feedback.setText(feedback)
        if footer is not None:
            self.footer.setText(footer)
        prog = f"   ·   trial {min(self.done + 1, self.total)}/{self.total}" if self.phase not in ("intro",) else ""
        self.header.setText(self.header_text + prog)

    def _after(self, seconds: float, fn) -> None:
        tok = self.token

        def run():
            if tok == self.token:
                fn()

        QTimer.singleShot(int(seconds * 1000), run)

    def _new_phase(self, name: str) -> None:
        self.phase = name
        self.token += 1

    def _dist_hint(self) -> str:
        c = self.block.cond_cfg
        return f"Distance: {c.get('distance', '?').upper()} ({c.get('distance_cm', '?')} cm above the keyboard)" if c else ""

    # ---- phases -------------------------------------------------------------------------
    def _show_intro(self) -> None:
        c = self.block.cond_cfg
        setup = c.get("setup", "") if c else ""
        kind = "PRACTICE (not saved as training data)" if self.block.kind == "practice" else f"{self.total} trials"
        self._set(
            "Ready",
            f"{setup}\n\n{self._dist_hint()}",
            f"{kind}. Rest your hands in your lap between trials.\n"
            "Calibration comes first (~16 s): keep your hands away and stay quiet.",
            feedback="",
            footer="SPACE start" if self.on_done else "SPACE start   ·   ESC quit",
        )

    def _start(self) -> None:
        self._new_phase("calibrating")
        try:
            self.block.start()
        except Exception as e:  # noqa: BLE001
            self._fatal(f"Could not start audio: {e!r}")
            return
        threading.Thread(target=self._calibrate_thread, daemon=True).start()
        self._poll_calibration()

    def _calibrate_thread(self) -> None:
        try:
            self.block.calibrate(self.cal_status)
        except Exception:  # noqa: BLE001
            pass

    def _poll_calibration(self) -> None:
        if self.phase != "calibrating":
            return
        self._set("Calibrating…", self.cal_status.get("text", ""), "", feedback="", footer="")
        err = self.block.recorder.error if self.block.recorder else None
        if self.cal_status.get("error") or err:
            self._fatal(f"Calibration failed: {self.cal_status.get('error') or err!r}")
            return
        if self.cal_status.get("done"):
            if not self.block.monitor.ready:
                self.feedback.setText("Live QC unavailable (no noise floor). Recording continues.")
            self._next_trial()
            return
        QTimer.singleShot(100, self._poll_calibration)

    def _next_trial(self) -> None:
        if self.block.recorder and self.block.recorder.error:
            self._fatal(f"Audio writer failed: {self.block.recorder.error!r}")
            return
        if self.pause_requested:
            self.pause_requested = False
            self._enter_pause()
            return
        if not self.queue:
            self._finish("complete")
            return
        self._new_phase("countdown")
        self.current = self.queue.pop(0)
        t = self.current
        self.block.log.log("trial_start", **self._trial_fields(t))
        pos = f"Start from: {t['position'].upper()} of the keyboard" if t.get("position") else ""
        self.bar.hide()
        self._set(
            f"Next: {t['display']}",
            t["instruction"],
            "\n".join(x for x in [pos, self._dist_hint()] if x),
            footer="R redo last   ·   P pause   ·   ESC ×2 end block",
        )
        self._after(self.timing["countdown_s"], self._go)

    def _go(self) -> None:
        self._new_phase("go")
        t = self.current
        self.block.log.log("cue", **self._trial_fields(t))
        self._set(f"GO: {t['display']}", t["instruction"], self.hint.text(), feedback="", title_color=GO)
        self._go_t0 = time.monotonic()
        self.bar.setValue(0)
        self.bar.show()
        self._bar_timer.start(30)
        self._after(self.timing["perform_s"], self._end_trial)

    def _tick_bar(self) -> None:
        frac = (time.monotonic() - self._go_t0) / self.timing["perform_s"]
        self.bar.setValue(int(1000 * min(1.0, frac)))
        if frac >= 1:
            self._bar_timer.stop()

    def _end_trial(self) -> None:
        self._new_phase("rest")
        self._bar_timer.stop()
        self.bar.hide()
        t = self.current
        self.block.log.log("trial_end", trial_id=t["trial_id"])
        t["cue_sample"] = self._last_cue_sample(t)
        self.last, self.current = t, None
        self.done += 1
        self._set("Relax", "Hands back to rest.", "", feedback="", footer="R redo last   ·   P pause   ·   ESC ×2 end block")
        self._after(self.feedback_at, self._show_feedback)
        self._after(self.rest_s, self._next_trial)

    def _last_cue_sample(self, t: dict) -> int | None:
        for ev in reversed(self.block.log.events):
            if ev["type"] == "cue" and ev.get("trial_id") == t["trial_id"]:
                return ev["sample"]
        return None

    def _show_feedback(self) -> None:
        t = self.last
        mon = self.block.monitor
        if t is None or t.get("cue_sample") is None:
            return
        if not mon.ready:
            self.feedback.setText("(live QC unavailable)")
            return
        fs = self.block.fs
        a = t["cue_sample"]
        b = a + int((self.timing["perform_s"] + self.block.collect_cfg["qc"]["window_pad_s"]) * fs)
        n = mon.count_events(a, b)
        self.block.log.log("feedback", trial_id=t["trial_id"], n_events=n)
        if t["kind"] == "gesture":
            msg = (
                ("✓ Detected", GO)
                if n == 1
                else ("⚠ No motion detected. Press R to redo.", WARN)
                if n == 0
                else (f"⚠ {n} motion events. Press R if that wasn't one clean gesture.", WARN)
            )
        elif t["kind"] in ("idle", "hover"):
            msg = ("✓ Still", GO) if n == 0 else ("⚠ Motion during a still trial. Press R to redo.", WARN)
        else:
            msg = ("✓ Recorded", MUTED)
        self.feedback.setText(msg[0])
        self.feedback.setStyleSheet(f"color: {msg[1]};")

    def _enter_pause(self) -> None:
        self._new_phase("paused")
        self.block.log.log("pause")
        self.bar.hide()
        self._set("Paused", "Press P to resume.", "", footer="R redo last   ·   P resume   ·   ESC ×2 end block")

    def _finish(self, status: str) -> None:
        self._new_phase("finishing")
        self._bar_timer.stop()
        self.bar.hide()
        self._set("Saving…", "", "", feedback="", footer="")
        QApplication.processEvents()
        try:
            self.block.finish(status)
            text = self.block.qc_text
            title = "Block complete" if status == "complete" else "Block ended early"
        except Exception as e:  # noqa: BLE001
            text, title = f"Error while saving: {e!r}", "Error"
            status = "error"
        self.final_status = status
        self._new_phase("done")
        self.instr.setText("")
        self._set(title, "", "", footer="SPACE to continue" if self.on_done else "SPACE or ESC to close")
        self.feedback.setStyleSheet(f"color: {FG};")
        self.feedback.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.feedback.setText(text)
        print(f"\n{title}: {self.block.dir}\n{text}\n", flush=True)
        if self.auto:
            QTimer.singleShot(500, self._close_or_done)

    def _fatal(self, msg: str) -> None:
        print(msg, flush=True)
        if self.block.started and not self.block.finished:
            try:
                self.block.finish("aborted")
            except Exception:  # noqa: BLE001
                pass
        self.final_status = "error"
        self.error_text = msg
        self._new_phase("done")
        self.bar.hide()
        self._set("Error", msg, "", footer="SPACE to continue" if self.on_done else "SPACE or ESC to close", title_color=WARN)
        if self.auto:
            QTimer.singleShot(500, self._close_or_done)

    def _close_or_done(self) -> None:
        if self.on_done is not None:
            cb, self.on_done = self.on_done, None  # call once
            cb(self.final_status or "aborted")
        else:
            self.close()

    # ---- trial bookkeeping --------------------------------------------------------------
    @staticmethod
    def _trial_fields(t: dict) -> dict:
        keys = ("trial_id", "label", "kind", "prompt", "position", "redo_of")
        return {k: t.get(k) for k in keys if t.get(k) is not None}

    def _redo_last(self) -> None:
        t = self.last
        if t is None or t.get("redone"):
            return
        t["redone"] = True
        self.block.log.log("redo", trial_id=t["trial_id"])
        self.redo_seq += 1
        copy = {k: v for k, v in t.items() if k not in ("cue_sample", "redone")}
        copy["trial_id"] = f"{t['trial_id']}r{self.redo_seq}"
        copy["redo_of"] = t["trial_id"]
        self.queue.insert(self.rng.randint(0, len(self.queue)), copy)
        self.total += 1
        self.feedback.setStyleSheet(f"color: {MUTED};")
        self.feedback.setText(f"↻ '{t['display']}' will be repeated later.")

    def _abort_current(self) -> None:
        t = self.current
        if t is None:
            return
        self.block.log.log("trial_aborted", trial_id=t["trial_id"])
        self.redo_seq += 1
        copy = {k: v for k, v in t.items() if k != "cue_sample"}
        copy["trial_id"] = f"{t['trial_id']}a{self.redo_seq}"
        copy["redo_of"] = t["trial_id"]
        self.queue.insert(0, copy)
        self.total += 1
        self.current = None

    # ---- input ------------------------------------------------------------------------
    def keyPressEvent(self, e) -> None:  # noqa: N802
        key = _CONTROL_KEYS.get(e.key())
        if self.block.started and not self.block.finished:
            self.block.log.log("key", source="ui", key=key or "other")
        if self.phase == "go" or key is None or e.isAutoRepeat():
            return
        if key == "space":
            if self.phase == "intro":
                self._start()
            elif self.phase == "done":
                self._close_or_done()
        elif key == "escape":
            if self.phase in ("intro", "done"):
                if self.on_done is None:
                    self.close()
            elif self.phase in ("countdown", "rest", "paused"):
                if time.monotonic() - self.esc_armed_at < 2.0:
                    if self.phase == "countdown":
                        self._abort_current()
                    self._finish("aborted")
                else:
                    self.esc_armed_at = time.monotonic()
                    self.feedback.setStyleSheet(f"color: {WARN};")
                    self.feedback.setText("Press ESC again to end the block.")
        elif key == "r" and self.phase in ("countdown", "rest", "paused"):
            self._redo_last()
        elif key == "p":
            if self.phase == "paused":
                self.block.log.log("resume")
                self._next_trial()
            elif self.phase == "countdown":
                self._abort_current()
                self._enter_pause()
            elif self.phase == "rest":
                self.pause_requested = True
                self.feedback.setStyleSheet(f"color: {MUTED};")
                self.feedback.setText("Pausing after this rest…")

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if self.block.started and not self.block.finished:
            self.block.log.log("click", source="ui")

    def abort_if_running(self) -> bool:
        """Finalise the recording as 'aborted' if it is still running. Returns True if it was."""
        self.token += 1  # cancel pending timers
        self._bar_timer.stop()
        if self.block.started and not self.block.finished:
            try:
                self.block.finish("aborted")
                print(f"\nBlock ended early: {self.block.dir}\n{self.block.qc_text}\n", flush=True)
            except Exception as ex:  # noqa: BLE001
                print(f"Error while saving: {ex!r}", flush=True)
            return True
        return False

    def closeEvent(self, e) -> None:  # noqa: N802
        self.abort_if_running()
        e.accept()


def run_block_ui(block: BlockSession, header: str, auto: bool = False, windowed: bool = False) -> int:
    app = QApplication.instance() or QApplication([])
    w = BlockWindow(block, header, auto=auto)
    if windowed:
        w.resize(1200, 800)
        w.show()
    else:
        w.showFullScreen()
    w.raise_()
    w.activateWindow()
    return app.exec()
