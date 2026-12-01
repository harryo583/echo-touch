"""Paced gesture rounds for the self-guided session (PyQt6).

A round is one continuous recording (calibration first) made of short SETS:
  ready screen (what to do, SPACE to start) → 3-2-1 → N beeps → quick feedback → next set
In a set the person does the same gesture (or alternates a natural pair: push/pull,
left/right) once per beep. Beeps are jittered so people react instead of anticipating.
Still/hover sets get beeps too, so a beep alone never predicts a gesture.

Each beep is one trial in the usual format: a `cue` event at the exact sample where the
beep started playing (from the renderer), with label, kind, set_id, rep and window_s
(time until the next beep), followed by `trial_end`. QC, status and index work unchanged.

Keys: SPACE start a set / continue · R redo the last set · ESC stop the running set (it restarts)
"""

from __future__ import annotations

import threading

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QApplication, QVBoxLayout, QWidget

from echotouch.audio.probe import make_beep
from echotouch.collect.block import BlockSession
from echotouch.collect.ui import BG, FG, GO, MUTED, WARN, _label, fix_height

GOOD_FRAC = 0.75       # gesture sets: share of beeps with a detected motion to count as fine
STILL_MAX_FRAC = 0.3   # still/hover sets: share of beeps with motion before we suggest a redo
CUE_LOG_DELAY_MS = 150  # the beep's start frame is known after the next audio callback


def round_sets(scfg: dict, rng: np.random.Generator) -> list[dict]:
    """The sets of one round, shuffled; avoids two none-sets back to back where possible."""
    sets = [dict(s) for s in scfg["sets"]]
    for _ in range(50):
        order = [sets[i] for i in rng.permutation(len(sets))]
        if not any("none" in a and "none" in b for a, b in zip(order, order[1:])):
            return order
    return order


def set_trials(st: dict, gestures_cfg: dict, rng: np.random.Generator, set_uid: str) -> list[dict]:
    """One trial per beep, with jittered intervals."""
    lo, hi = st["interval_s"]
    out = []
    if "labels" in st:
        labs = st["labels"]
        for r in range(st["reps"]):
            lab = labs[r % len(labs)]
            out.append({"label": lab, "kind": "gesture", "prompt": lab, "cue_text": st.get("cue", {}).get(lab, lab)})
    elif st["none"] == "random":
        prompts = list(gestures_cfg["random_motion_prompts"])
        rng.shuffle(prompts)
        while len(prompts) < st["reps"]:
            prompts += prompts
        for p in prompts[: st["reps"]]:
            out.append({"label": "none", "kind": "random", "prompt": p["id"], "cue_text": p["text"]})
    else:
        for _ in range(st["reps"]):
            out.append({"label": "none", "kind": st["none"], "prompt": st["none"], "cue_text": st.get("cue_text", "")})
    for r, t in enumerate(out):
        t.update(trial_id=f"{set_uid}_{r:02d}", set_id=set_uid, rep=r, interval_s=round(float(rng.uniform(lo, hi)), 3))
    return out


def round_minutes(scfg: dict) -> float:
    beeps = sum(s["reps"] * sum(s["interval_s"]) / 2 for s in scfg["sets"])
    overhead = len(scfg["sets"]) * (6 + scfg["cue"]["countdown_s"]) + 20  # ready screens + calibration
    return (beeps + overhead) / 60


class RoundWindow(QWidget):
    """One paced round. Embedded in the wizard; calls on_done(status) at the end."""

    def __init__(
        self,
        block: BlockSession,
        sets: list[dict],
        gestures_cfg: dict,
        cue_cfg: dict,
        round_cfg: dict,
        round_no: int,
        header: str,
        rng: np.random.Generator,
        audio_cues: bool = True,
        auto: bool = False,
        on_done=None,
        parent=None,
    ):
        super().__init__(parent)
        self.block, self.sets, self.gcfg = block, sets, gestures_cfg
        self.cue_cfg, self.round_cfg, self.round_no = cue_cfg, round_cfg, round_no
        self.header_text, self.rng, self.audio_cues, self.auto = header, rng, audio_cues, auto
        self.on_done = on_done
        self.beep = make_beep(block.fs, cue_cfg["beep_hz"], cue_cfg["beep_ms"], cue_cfg["beep_dbfs"])
        self.phase = "intro"
        self.token = 0
        self.i = 0                 # current set index
        self.attempt = 0
        self.trials: list[dict] = []
        self.k = 0
        self.cal_status: dict = {}
        self.final_status: str | None = None
        self.error_text = ""
        self.set_results: list[dict] = []

        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet(f"background: {BG};")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(80, 40, 80, 40)
        self.header = fix_height(_label(16, MUTED), 30)
        self.title = fix_height(_label(64, FG, bold=True), 230)
        self.body = fix_height(_label(26), 150)
        self.hint = fix_height(_label(20, MUTED), 90)
        self.count = fix_height(_label(22, MUTED), 44)
        self.footer = fix_height(_label(18, MUTED), 40)
        lay.addWidget(self.header)
        lay.addStretch(2)
        lay.addWidget(self.title)
        lay.addSpacing(20)
        lay.addWidget(self.body)
        lay.addSpacing(12)
        lay.addWidget(self.hint)
        lay.addSpacing(24)
        lay.addWidget(self.count)
        lay.addStretch(3)
        lay.addWidget(self.footer)
        self._intro()

    # ---- helpers -------------------------------------------------------------------------------
    def _show(self, title="", body="", hint="", count="", footer="", color=FG, size=64) -> None:
        self.header.setText(self.header_text)
        self.title.setText(title)
        f = self.title.font()
        f.setPointSize(size)
        self.title.setFont(f)
        self.title.setStyleSheet(f"color: {color};")
        self.body.setText(body)
        self.hint.setText(hint)
        self.count.setText(count)
        self.footer.setText(footer)

    def _phase(self, name: str) -> int:
        self.phase = name
        self.token += 1
        return self.token

    def _after(self, seconds: float, fn) -> None:
        tok = self.token
        QTimer.singleShot(int(seconds * 1000), lambda: tok == self.token and fn())

    def _auto(self, fn, delay=0.3) -> None:
        if self.auto:
            self._after(delay, fn)

    # ---- intro + calibration -------------------------------------------------------------------
    def _intro(self) -> None:
        self._phase("intro")
        rc = self.round_cfg
        self._show(
            rc.get("title", f"Part {self.round_no}"),
            rc.get("setup", ""),
            f"{len(self.sets)} short sets. First, 15 seconds of calibration: hands in your lap, stay quiet.",
            footer="SPACE  start",
            size=52,
        )
        self._auto(self._start)

    def _start(self) -> None:
        self._phase("calibrating")
        try:
            self.block.start()
        except Exception as e:  # noqa: BLE001
            return self._fatal(f"Could not start audio: {e!r}")
        threading.Thread(target=self._cal_thread, daemon=True).start()
        self._poll_cal()

    def _cal_thread(self) -> None:
        try:
            self.block.calibrate(self.cal_status)
        except Exception:  # noqa: BLE001
            pass

    def _poll_cal(self) -> None:
        if self.phase != "calibrating":
            return
        self._show("Calibrating…", "Hands in your lap. Stay quiet.", self.cal_status.get("text", ""), size=52)
        err = self.cal_status.get("error") or (self.block.recorder.error if self.block.recorder else None)
        if err:
            return self._fatal(f"Calibration failed: {err!r}")
        if self.cal_status.get("done"):
            return self._ready()
        QTimer.singleShot(100, self._poll_cal)

    # ---- sets ----------------------------------------------------------------------------------
    def _ready(self, note: str = "") -> None:
        if self.i >= len(self.sets):
            return self._finish("complete")
        self._phase("ready")
        st = self.sets[self.i]
        rc = self.round_cfg
        dist = f"Distance: {rc.get('distance', '').upper()}, {rc.get('distance_cm', '')} cm above the keys"
        self._show(
            st["title"],
            st["how"],
            dist if "labels" in st or st.get("none") == "hover" else "",
            count=note or f"set {self.i + 1} of {len(self.sets)}  ·  {st['reps']} beeps",
            footer="SPACE  start this set",
            size=60,
        )
        if note:
            self.count.setStyleSheet(f"color: {WARN};")
        else:
            self.count.setStyleSheet(f"color: {MUTED};")
        self._auto(self._countdown)

    def _countdown(self) -> None:
        self._phase("countdown")
        st = self.sets[self.i]
        self.attempt += 1
        uid = f"r{self.round_no}s{self.i:02d}a{self.attempt}"
        self.trials = set_trials(st, self.gcfg, self.rng, uid)
        self.k = 0
        self.block.log.log("set_start", set_id=uid, set_name=st["id"], set_index=self.i, reps=st["reps"],
                           audio_cues=self.audio_cues)
        n = 3
        step = self.cue_cfg["countdown_s"] / n
        for j in range(n):
            self._after(j * step, lambda j=j: self._show(str(n - j), st["how"], "", footer="ESC  stop", size=96))
        self._after(n * step, self._run)

    def _run(self) -> None:
        self._phase("running")
        self._next_beep()

    def _next_beep(self) -> None:
        if self.phase != "running":
            return
        log = self.block.log
        if self.k > 0:
            prev = self.trials[self.k - 1]
            log.log("trial_end", trial_id=prev["trial_id"])
        if self.k >= len(self.trials):
            return self._set_done()
        t = self.trials[self.k]
        if self.audio_cues:
            self.block.renderer.play_oneshot(self.beep, None, tag=t["trial_id"])
        t["_t_play"] = self.block.recorder.sample_now()
        st = self.sets[self.i]
        size = 72 if t["kind"] != "random" else 40
        self._show(t["cue_text"], "", "", count=f"{self.k + 1} / {len(self.trials)}", footer="ESC  stop",
                   color=GO, size=size)
        self.count.setStyleSheet(f"color: {MUTED};")
        if st.get("none") in ("idle", "hover"):
            self.body.setText(st["how"])
        QTimer.singleShot(250, lambda tok=self.token: tok == self.token and self.title.setStyleSheet(f"color: {FG};"))
        QTimer.singleShot(CUE_LOG_DELAY_MS, lambda tok=self.token, t=t: tok == self.token and self._log_cue(t))
        self.k += 1
        self._after(t["interval_s"], self._next_beep)

    def _log_cue(self, t: dict) -> None:
        start = self.block.renderer.oneshot_starts.pop(t["trial_id"], None) if self.audio_cues else None
        sample = start if start is not None else t["_t_play"]
        t["cue_sample"] = sample
        fields = {k: t[k] for k in ("trial_id", "label", "kind", "prompt", "set_id", "rep")}
        self.block.log.log(
            "cue", sample=sample, window_s=t["interval_s"], cue="beep" if start is not None else "visual", **fields
        )

    def _set_done(self) -> None:
        self._phase("checking")
        self._show("✓", "", "", color=GO, size=72)
        # Give the detector time to close the last event (hang + buffering).
        self._after(0.7, self._feedback)

    def _feedback(self) -> None:
        st = self.sets[self.i]
        mon = self.block.monitor
        fs = self.block.fs
        n_hit = n_moved = total = 0
        for t in self.trials:
            a = t.get("cue_sample")
            if a is None:
                continue
            total += 1
            n = mon.count_events(a, a + int(t["interval_s"] * fs)) if mon.ready else 0
            n_hit += n >= 1
            n_moved += n >= 1
        res = {"set_id": self.trials[0]["set_id"] if self.trials else None, "name": st["id"], "beeps": total}
        ok, msg = True, ""
        if not mon.ready:
            pass
        elif "labels" in st:
            res["detected"] = n_hit
            if total and n_hit / total < GOOD_FRAC:
                ok = False
                msg = (f"Only {n_hit} of {total} were picked up. Try gesturing a bit closer and a bit bigger,\n"
                       "starting right after each beep.")
        elif st.get("none") in ("idle", "hover"):
            res["moved"] = n_moved
            if total and n_moved / total > STILL_MAX_FRAC:
                ok = False
                msg = "We picked up quite a bit of movement. Try to keep completely still during this set."
        self.block.log.log("set_end", ok=ok, **res)
        self.set_results.append({**res, "ok": ok})
        if ok:
            self.i += 1
            self._phase("good")
            self._show("✓  Nice!", "", "", color=GO, size=60)
            self._after(0.8, self._ready)
        else:
            self._phase("retry")
            self._show("Hmm…", msg, "", footer="R  redo this set    ·    SPACE  continue anyway", color=WARN, size=60)
            self._auto(self._continue)

    def _continue(self) -> None:
        self.i += 1
        self._ready()

    def _redo(self) -> None:
        for t in self.trials:
            if t.get("cue_sample") is not None:
                self.block.log.log("redo", trial_id=t["trial_id"])
        self._ready()

    def _stop_set(self) -> None:
        """ESC while beeping: discard this attempt and show the same set again."""
        self._phase("stopping")
        for t in self.trials[: self.k]:
            self.block.log.log("trial_aborted", trial_id=t["trial_id"])
        self.block.log.log("set_end", set_id=self.trials[0]["set_id"] if self.trials else None, stopped=True)
        QTimer.singleShot(CUE_LOG_DELAY_MS + 50, lambda: self._ready("Stopped. Press SPACE to start this set again."))

    # ---- end -----------------------------------------------------------------------------------
    def _finish(self, status: str) -> None:
        self._phase("finishing")
        self._show("Saving…", "", "", size=52)
        QApplication.processEvents()
        try:
            self.block.finish(status)
        except Exception as e:  # noqa: BLE001
            status = "error"
            self.error_text = f"Error while saving: {e!r}"
        self.final_status = status
        print(f"\nRound {self.round_no} {status}: {self.block.dir}\n{self.block.qc_text}\n", flush=True)
        self._phase("done")
        self._done()

    def _done(self) -> None:
        if self.on_done is not None:
            cb, self.on_done = self.on_done, None
            cb(self.final_status or "aborted")

    def _fatal(self, msg: str) -> None:
        print(msg, flush=True)
        self.error_text = msg
        if self.block.started and not self.block.finished:
            try:
                self.block.finish("aborted")
            except Exception:  # noqa: BLE001
                pass
        self.final_status = "error"
        self._phase("done")
        self._done()

    def abort_if_running(self) -> bool:
        self.token += 1
        if self.block.started and not self.block.finished:
            try:
                self.block.finish("aborted")
            except Exception as ex:  # noqa: BLE001
                print(f"Error while saving: {ex!r}", flush=True)
            return True
        return False

    # ---- keys ----------------------------------------------------------------------------------
    def keyPressEvent(self, e) -> None:  # noqa: N802
        if e.isAutoRepeat():
            return
        k = {Qt.Key.Key_Space: "space", Qt.Key.Key_Return: "space", Qt.Key.Key_Escape: "esc",
             Qt.Key.Key_R: "r"}.get(e.key())
        if self.block.started and not self.block.finished:
            self.block.log.log("key", source="ui", key=k or "other")
        if k == "space":
            if self.phase == "intro":
                self._start()
            elif self.phase == "ready":
                self._countdown()
            elif self.phase == "retry":
                self._continue()
        elif k == "r" and self.phase == "retry":
            self._redo()
        elif k == "esc" and self.phase in ("running", "countdown"):
            self._stop_set()

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if self.block.started and not self.block.finished:
            self.block.log.log("click", source="ui")
