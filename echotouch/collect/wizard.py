"""Self-guided ~20 min session (`python -m echotouch.collect session`), PyQt6.

One person, one room, one laptop, no terminal use needed:

  welcome + consent → about you (hand, room, desk/lap) → setup checklist
  → hardware check (~40 s) → practice (1 rep of each gesture)
  → block 1 → block 2 → block 3 (near/quiet, mid/phone music, far/room; order rotated per person)
  → 2 min of normal laptop use → one zip file to send back

Progress is saved after every step in data/visits/<visit_id>.json. Quitting (Cmd+Q or
closing the window) keeps everything recorded so far; running it again offers to resume.
Each recording is an ordinary session directory, so status/qc/index treat it like any block.
"""

from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QApplication, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from echotouch.collect import kit, macos
from echotouch.collect.block import BlockSession
from echotouch.collect.free import record_free
from echotouch.collect.protocol import build_trials, select_gestures
from echotouch.collect.session import DataStore, LiveSession, random_participant_id, slug
from echotouch.collect.ui import BG, FG, GO, MUTED, WARN, BlockWindow, _label
from echotouch.config import ToneConfig

STEP_MINUTES = {"hwcheck": 1.0, "practice": 1.0, "block": 5.5}
FREE_IDEAS = [
    "Scroll through a web page or your email.",
    "Type a message or a few sentences anywhere.",
    "Reach for your drink, take a sip, put it back.",
    "Talk or hum for a bit.",
    "Move the cursor around with the trackpad.",
    "Lean back, stretch, adjust how you sit.",
]


@dataclass
class SessionContext:
    store: DataStore
    collect_cfg: dict
    gestures_cfg: dict
    tone_cfg: ToneConfig
    participant: str | None = None  # use an existing participant (e.g. the owner) instead of a new F-XXXX
    room: str | None = None
    in_device: str | None = None
    out_device: str | None = None
    sim: bool = False
    auto: bool = False
    windowed: bool = False
    reps: int | None = None
    quick: bool = False
    free_minutes: float | None = None
    force_new: bool = False
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    @property
    def scfg(self) -> dict:
        return self.collect_cfg["session"]

    def block_cfg(self) -> dict:
        b = dict(self.scfg["block"])
        if self.reps:
            b["reps_per_gesture"] = self.reps
        if self.quick:
            b.update(reps_per_gesture=1, idle_trials=1, hover_trials=1, random_motion_trials=1)
        return b


class Wizard(QWidget):
    def __init__(self, ctx: SessionContext):
        super().__init__()
        self.ctx = ctx
        self.store = ctx.store
        self.visit: dict | None = None
        self.keys: dict[str, callable] = {}
        self.token = 0
        self.block_win: BlockWindow | None = None
        self.block_step: str | None = None
        self.free_thread: threading.Thread | None = None
        self.free_stop = threading.Event()
        self.free_state: dict = {}
        self.free_session: LiveSession | None = None
        self.timer_win: QWidget | None = None
        self.hw_state: dict = {}
        self.hw_attempts = 0
        self.answers: dict = {}
        self.shut_down = False
        self.exit_code = 0
        self.volume_before = None if ctx.sim else macos.get_volume()

        self.setWindowTitle("EchoTouch session")
        self.setStyleSheet(f"background: {BG};")
        self.stack = QStackedWidget(self)
        self.info = QWidget()
        lay = QVBoxLayout(self.info)
        lay.setContentsMargins(80, 40, 80, 40)
        self.header = _label(16, MUTED)
        self.title = _label(48, FG, bold=True)
        self.body = _label(22)
        self.hint = _label(18, MUTED)
        self.footer = _label(16, MUTED)
        lay.addWidget(self.header)
        lay.addStretch(2)
        lay.addWidget(self.title)
        lay.addSpacing(24)
        lay.addWidget(self.body)
        lay.addSpacing(16)
        lay.addWidget(self.hint)
        lay.addStretch(3)
        lay.addWidget(self.footer)
        self.stack.addWidget(self.info)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.stack)
        QApplication.instance().aboutToQuit.connect(self._shutdown)
        QTimer.singleShot(0, self._begin)

    # ---- screens -------------------------------------------------------------------------------
    def screen(self, title, body="", hint="", keys=None, auto=None, color=FG, footer=None) -> None:
        """Show an info screen. keys: list of (key, label, fn); key is 'space', 'esc' or a letter/digit."""
        self.token += 1
        self.stack.setCurrentWidget(self.info)
        self.header.setText(self._header())
        self.title.setText(title)
        self.title.setStyleSheet(f"color: {color};")
        self.body.setText(body)
        self.hint.setText(hint)
        keys = keys or []
        self.keys = {k: fn for k, _, fn in keys}
        names = {"space": "SPACE", "esc": "ESC"}
        self.footer.setText(
            footer if footer is not None else "   ·   ".join(f"{names.get(k, k.upper())}  {lab}" for k, lab, _ in keys if lab)
        )
        self.setFocus()
        if self.ctx.auto and auto and auto in self.keys:
            tok = self.token
            QTimer.singleShot(200, lambda: tok == self.token and self._press(auto))

    def _header(self) -> str:
        v = self.visit
        if not v:
            return "EchoTouch"
        steps = kit.visit_steps(len(v["block_order"]))
        nxt = kit.next_step(v)
        i = steps.index(nxt) + 1 if nxt else len(steps)
        left = sum(self._step_minutes(s) for s in steps[steps.index(nxt):]) if nxt else 0
        return f"EchoTouch  ·  {v['participant']}  ·  step {i} of {len(steps)}  ·  about {left:.0f} min left"

    def _step_minutes(self, s: str) -> float:
        if s == "free":
            return self._free_minutes() + 0.5
        return STEP_MINUTES["block" if s.startswith("block") else s]

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if self.stack.currentWidget() is not self.info or e.isAutoRepeat():
            return
        k = {Qt.Key.Key_Space: "space", Qt.Key.Key_Escape: "esc", Qt.Key.Key_Return: "space"}.get(e.key())
        self._press(k or e.text().lower())

    def _press(self, k: str) -> None:
        fn = self.keys.get(k)
        if fn:
            self.token += 1  # one action per screen
            self.keys = {}
            fn()

    # ---- start / resume --------------------------------------------------------------------------
    def _begin(self) -> None:
        v = None if self.ctx.force_new else kit.unfinished_visit(self.store, include_sim=self.ctx.sim)
        if v and self.ctx.participant and v["participant"] != self.ctx.participant:
            v = None
        if v:
            self.visit = v
            nxt = kit.next_step(v)
            self.screen(
                "Welcome back",
                f"You have an unfinished session ({v['participant']}).\nNext: {self._step_name(nxt)}.",
                "Everything you recorded before is kept.",
                [
                    ("space", "continue where you left off", self._run_step),
                    ("e", "stop here and make the file to send", self._end_early),
                    ("n", "start a new session (someone else)", self._start_new),
                ],
                auto="space",
            )
        else:
            self._welcome()

    def _start_new(self) -> None:
        if self.visit:
            self.visit["status"] = "abandoned"
            kit.save_visit(self.store, self.visit)
        self.visit = None
        self._welcome()

    def _welcome(self) -> None:
        vol = self.ctx.scfg["system_volume"]
        self.screen(
            "EchoTouch",
            "We're teaching a laptop to see hand gestures using sound, like a bat.\n"
            "This takes about 20 minutes. You'll follow prompts on this screen and wave your hand above the keyboard.",
            "How it works: the speakers play very high tones (most adults can't hear them) and the microphone records "
            "their echoes off your hand.\n\n"
            "Saved: the microphone signal with everything below 15 kHz removed (speech isn't recorded intelligibly), "
            "the timing of the prompts, and your laptop model. No camera, no name, no keystrokes.\n"
            f"Your volume is set to {vol}% during the session and restored afterwards. "
            "Nothing leaves your laptop unless you send the file at the end. You can stop any time.",
            [("space", "I agree, let's start", self._about_hand), ("esc", "quit", self.close)],
            auto="space",
        )

    def _about_hand(self) -> None:
        if self.ctx.participant:
            self.answers["handedness"] = self.store.participant(self.ctx.participant).get("handedness")
            return self._about_room()

        def pick(h):
            self.answers["handedness"] = h
            self._about_room()

        self.screen(
            "Which hand will you gesture with?",
            "Use the same hand for the whole session.",
            "",
            [("r", "right", lambda: pick("right")), ("l", "left", lambda: pick("left"))],
            auto="r",
        )

    def _about_room(self) -> None:
        types = self.ctx.scfg["room_types"]

        def pick(t):
            self.answers["room_type"] = t
            self._about_placement()

        self.screen(
            "Where are you?",
            "\n".join(f"{i + 1}   {t.replace('-', ' ')}" for i, t in enumerate(types)),
            "Press the number.",
            [(str(i + 1), "", (lambda t=t: pick(t))) for i, t in enumerate(types)],
            auto="1",
            footer="",
        )

    def _about_placement(self) -> None:
        def pick(p):
            self.answers["placement"] = p
            self._create_visit()
            self._checklist()

        self.screen(
            "Where is the laptop?",
            "D   on a desk or table\nL   on your lap",
            "Keep it there for the whole session.",
            [("d", "desk/table", lambda: pick("desk")), ("l", "lap", lambda: pick("lap"))],
            auto="d",
        )

    def _create_visit(self) -> None:
        a = self.answers
        if self.ctx.participant:
            pid = self.ctx.participant
        else:
            machine = macos.machine_info()
            for _ in range(20):
                pid = random_participant_id()
                if pid not in self.store.participants():
                    break
            self.store.add_participant(
                a["handedness"], owner=False, pid=pid, extra={"source": "session", "machine": machine}
            )
        room = slug(self.ctx.room) if self.ctx.room else f"{pid.lower()}-{a['room_type']}"
        order = list(self.ctx.scfg["blocks"])
        r = int(self.ctx.rng.integers(len(order)))
        order = order[r:] + order[:r]  # rotate: each condition is first for a third of people
        self.visit = kit.new_visit(
            self.store,
            pid,
            room,
            order,
            {
                "room_type": a["room_type"],
                "placement": a["placement"],
                "handedness": a["handedness"],
                "gestures": self.ctx.scfg["gestures"],
                "machine": macos.machine_info(),
                "volume_before": self.volume_before,
                "sim": self.ctx.sim,
            },
        )

    def _checklist(self) -> None:
        warn = []
        if not self.ctx.sim:
            try:
                from echotouch.audio.recorder import device_info, resolve_device

                din = device_info(resolve_device(self.ctx.in_device, "input"))
                dout = device_info(resolve_device(self.ctx.out_device, "output"))
                warn = macos.route_warnings(din["name"], dout["name"])
            except Exception as e:  # noqa: BLE001
                warn = [f"Couldn't open the audio devices: {e}"]
        self.screen(
            "Before we start",
            "☐  Charger plugged in\n"
            "☐  Do Not Disturb on (Control Center → Focus)\n"
            "☐  Zoom / Teams / music apps closed\n"
            "☐  No headphones or AirPods connected\n"
            "☐  Sitting as you normally would, laptop lid at its usual angle",
            ("⚠  " + "\n⚠  ".join(warn) + "\nFix this in System Settings → Sound, then press SPACE.") if warn else "",
            [("space", "ready", self._run_step)],
            auto="space",
            color=FG,
        )

    # ---- step dispatch ---------------------------------------------------------------------------
    def _step_name(self, s: str | None) -> str:
        if s is None:
            return "make the file to send"
        if s.startswith("block_"):
            i = int(s.split("_")[1])
            c = self.ctx.scfg["blocks"][self.visit["block_order"][i - 1]]
            return f"gesture block {i} of {len(self.visit['block_order'])} ({c['distance']}, {c['background']})"
        return {"hwcheck": "sound check", "practice": "practice", "free": "2 minutes of normal laptop use"}[s]

    def _run_step(self) -> None:
        s = kit.next_step(self.visit)
        self._apply_volume()
        if s is None:
            self._finish_visit("done")
        elif s == "hwcheck":
            self._hw_intro()
        elif s == "practice" or s.startswith("block_"):
            self._start_block(s)
        elif s == "free":
            self._free_intro()

    def _apply_volume(self) -> None:
        if not self.ctx.sim:
            macos.set_volume(self.ctx.scfg["system_volume"], muted=False)

    def _set_step(self, s: str, **fields) -> None:
        st = self.visit["steps"].setdefault(s, {})
        st.update(fields)
        kit.save_visit(self.store, self.visit)

    def _note_session(self, s: str, session: LiveSession) -> None:
        if session.dir is None:
            return
        st = self.visit["steps"].setdefault(s, {})
        al = st.setdefault("all_sessions", [])
        if session.dir.name not in al:
            al.append(session.dir.name)
        kit.save_visit(self.store, self.visit)

    def _session_meta(self) -> dict:
        v = self.visit
        vol = None if self.ctx.sim else macos.get_volume()
        return {
            "protocol": "session",
            "visit_id": v["visit_id"],
            "room_type": v.get("room_type"),
            "placement": v.get("placement"),
            "lid_angle_deg": None,
            "gestures": self.ctx.scfg["gestures"],
            "machine": v.get("machine"),
            "system_volume": vol,
            "notes": "",
        }

    # ---- hardware check --------------------------------------------------------------------------
    def _hw_intro(self) -> None:
        self.screen(
            "Sound check",
            "About 40 seconds. Put your hands in your lap and stay quiet.\n"
            "When the screen says TALK, talk normally for 6 seconds (count out loud, or read anything).",
            "If macOS asks to let Terminal use the microphone, click Allow.",
            [("space", "start", self._hw_run)],
            auto="space",
        )

    def _hw_run(self) -> None:
        from echotouch.collect.hwcheck import run_hwcheck

        self.hw_state = {"text": "Starting…"}
        self.hw_attempts += 1
        st = self.hw_state

        def work():
            try:
                st["report"] = run_hwcheck(
                    self.ctx.tone_cfg,
                    self.store.hwcheck_dir,
                    in_device=self.ctx.in_device,
                    out_device=self.ctx.out_device,
                    quiet_s=self.ctx.scfg["hwcheck_quiet_s"],
                    sim=self.ctx.sim,
                    on_step=lambda m: st.update(text=m),
                )
            except Exception as e:  # noqa: BLE001
                st["error"] = repr(e)
            st["done"] = True

        threading.Thread(target=work, daemon=True).start()
        self.screen("Sound check", "Starting…", "", [])
        self._hw_poll(self.token)

    def _hw_poll(self, tok: int) -> None:
        if tok != self.token:
            return
        st = self.hw_state
        if st.get("done"):
            if st.get("error"):
                self.screen(
                    "The sound check couldn't run",
                    st["error"],
                    "Check that no other app is using the microphone, then retry.",
                    [("r", "retry", self._hw_run), ("e", "stop and make the file to send", self._hw_give_up)],
                    color=WARN,
                    auto="e",
                )
            else:
                self._hw_heard(st["report"])
            return
        text = st.get("text", "")
        talk = "TALK" in text
        self.title.setText("Talk now" if talk else "Sound check")
        self.title.setStyleSheet(f"color: {GO if talk else FG};")
        self.body.setText(
            "Talk normally (count, read anything). Keep your hands still." if talk else "Hands in your lap. Stay quiet."
        )
        self.hint.setText(text)
        QTimer.singleShot(100, lambda: self._hw_poll(tok))

    def _hw_heard(self, report: dict) -> None:
        def pick(ans):
            report["heard_tone"] = ans
            try:
                from echotouch.collect.session import write_json

                write_json(Path(report["dir"]) / "report.json", report)
            except Exception:  # noqa: BLE001
                pass
            self._hw_verdict(report)

        self.screen(
            "Could you hear anything?",
            "During the check, did you hear a high-pitched tone, whine or buzz from the laptop?",
            "",
            [("y", "yes", lambda: pick(True)), ("n", "no", lambda: pick(False))],
            auto="n",
        )

    def _hw_verdict(self, r: dict) -> None:
        v = r["verdict"]
        try:
            rel = str(Path(r["dir"]).resolve().relative_to(self.store.root.resolve()))
        except ValueError:
            rel = r["dir"]
        record = {
            "report_dir": rel,  # relative to the data folder: no local paths in the export
            "go": v["go"],
            "verdict": v,
            "heard_tone": r.get("heard_tone"),
            "attempts": self.hw_attempts,
            "min_tone_snr_db": round(min(r["tone_snr_db"].values()), 1) if r.get("tone_snr_db") else None,
        }

        def accept(status="complete"):
            self._set_step("hwcheck", status=status, **record)
            self._run_step()

        if r.get("mic_silent"):
            self._set_step("hwcheck", status="failed", **record)
            self.screen(
                "The microphone recorded silence",
                "macOS needs to let Terminal use the microphone:\n"
                "System Settings → Privacy & Security → Microphone → turn on Terminal.\n\n"
                "Then press R. If it's already on, quit (Cmd+Q) and double-click run_session.command again.",
                "",
                [("r", "retry", self._hw_run), ("e", "stop and make the file to send", self._hw_give_up)],
                color=WARN,
                auto="e",
            )
        elif not v["snr_ok"]:
            self._set_step("hwcheck", status="failed", **record)
            self.screen(
                "This laptop's speakers are too quiet at our tones",
                "Check that the sound comes from the laptop's own speakers (not headphones or a monitor) "
                "and that nothing else is playing, then retry.\n\n"
                "If it fails again, this laptop can't be used. Please still send the small file: "
                "it tells us which laptops work.",
                "",
                [("r", "retry", self._hw_run), ("e", "stop and make the file to send", self._hw_give_up)],
                color=WARN,
                auto="e",
            )
        elif not v["go"]:
            issues = []
            if not v["agc_ok"]:
                issues.append(
                    "The microphone adjusts its own level. If Control Center shows 'Mic Mode', set it to Standard."
                )
            if not v["drift_ok"]:
                issues.append("The signal drifted: something moved. Keep hands and laptop still and retry.")
            if not v["buzz_ok"]:
                issues.append("The speakers added a little audible buzz. That's fine if you can barely hear it.")
            self.screen(
                "Sound check: mostly OK",
                "\n\n".join(issues),
                "You can retry once, or continue: the recording still works.",
                [("r", "retry", self._hw_run), ("space", "continue", lambda: accept("complete"))],
                auto="space",
            )
        else:
            self.screen(
                "✓  Sound check passed",
                "Next: a short practice of the six gestures.",
                "",
                [("space", "continue", accept)],
                color=GO,
                auto="space",
            )

    def _hw_give_up(self) -> None:
        self._finish_visit("hw_failed")

    # ---- gesture blocks ----------------------------------------------------------------------------
    def _start_block(self, s: str) -> None:
        ctx, v = self.ctx, self.visit
        practice = s == "practice"
        order = v["block_order"]
        # Practice at the near distance (easiest to learn), whatever the rotated block order.
        cond = next(iter(ctx.scfg["blocks"])) if practice else order[int(s.split("_")[1]) - 1]
        cond_cfg = ctx.scfg["blocks"][cond]
        seed = int(ctx.rng.integers(2**31))
        block_cfg = ctx.block_cfg()
        gcfg = select_gestures(ctx.gestures_cfg, ctx.scfg["gestures"])
        trials = build_trials(gcfg, block_cfg, np.random.default_rng(seed), practice=practice)
        try:
            block = BlockSession(
                store=self.store,
                kind="practice" if practice else "block",
                participant=v["participant"],
                room=v["room"],
                tone_cfg=ctx.tone_cfg,
                collect_cfg=ctx.collect_cfg,
                trials=trials,
                timing=dict(ctx.collect_cfg["timing"]),
                condition=cond,
                cond_cfg=cond_cfg,
                tag=cond,
                meta_extra={**self._session_meta(), "seed": seed, "block_cfg": block_cfg, "visit_step": s},
                in_device=ctx.in_device,
                out_device=ctx.out_device,
                sim=ctx.sim,
                seed=seed,
            )
        except Exception as e:  # noqa: BLE001
            return self._step_error(s, f"Audio setup failed: {e}")
        if practice:
            label = "Practice: one of each gesture. Watch the instructions; nothing here is used for training."
        else:
            i = int(s.split("_")[1])
            label = f"Block {i} of {len(order)}"
        header = f"{self._header()}   ·   {label}"
        orig_start = block.start

        def start_and_note():  # record the session in the visit as soon as it exists (crash safety)
            orig_start()
            self._note_session(s, block)

        block.start = start_and_note
        self.block_step = s
        bw = BlockWindow(block, header, auto=ctx.auto, on_done=lambda status: self._block_done(s, block, status))
        self.block_win = bw
        self.stack.addWidget(bw)
        self.stack.setCurrentWidget(bw)
        bw.setFocus()

    def _block_done(self, s: str, block: BlockSession, status: str) -> None:
        bw, self.block_win, self.block_step = self.block_win, None, None
        self._note_session(s, block)
        if status in ("complete", "aborted") and block.dir is not None:
            self._set_step(
                s,
                status=status,
                session_id=block.dir.name,
                condition=block.condition,
                qc_single_event_frac=(block.qc or {}).get("single_event_frac"),
            )
            self._cleanup_widget(bw)
            self._run_step()
        else:
            self._cleanup_widget(bw)
            self._step_error(s, getattr(bw, "error_text", "The recording stopped with an error."))

    def _cleanup_widget(self, w: QWidget | None) -> None:
        if w is not None:
            self.stack.removeWidget(w)
            w.deleteLater()
        self.stack.setCurrentWidget(self.info)
        self.setFocus()

    def _step_error(self, s: str, msg: str) -> None:
        self._set_step(s, last_error=msg)
        self.screen(
            "Something went wrong",
            msg,
            "Retrying usually works. If it keeps failing, stop and send the file; what you recorded is kept.",
            [("r", "retry this step", self._run_step), ("e", "stop and make the file to send", self._end_early)],
            color=WARN,
            auto="e",
        )

    # ---- free activity -----------------------------------------------------------------------------
    def _free_minutes(self) -> float:
        return float(self.ctx.free_minutes if self.ctx.free_minutes is not None else self.ctx.scfg["free_minutes"])

    def _free_intro(self) -> None:
        m = self._free_minutes()
        self.screen(
            f"Last part: {m:g} minutes of normal use",
            "This window will shrink to a small timer. Then just use your laptop as you normally would: "
            "browse, type, scroll, reach for a drink, talk.\nDon't do the gestures.",
            "First comes ~16 s of calibration: hands away from the laptop, stay quiet.",
            [("space", "start", self._free_run)],
            auto="space",
        )

    def _free_run(self) -> None:
        ctx, v = self.ctx, self.visit
        try:
            sess = LiveSession(
                store=self.store,
                kind="free",
                participant=v["participant"],
                room=v["room"],
                tone_cfg=ctx.tone_cfg,
                collect_cfg=ctx.collect_cfg,
                meta_extra={
                    **self._session_meta(),
                    "activity": "normal laptop use (session)",
                    "planned_minutes": self._free_minutes(),
                    "visit_step": "free",
                },
                in_device=ctx.in_device,
                out_device=ctx.out_device,
                sim=ctx.sim,
            )
        except Exception as e:  # noqa: BLE001
            return self._step_error("free", f"Audio setup failed: {e}")
        self.free_session = sess
        self.free_stop = threading.Event()
        self.free_state = {"phase": "starting"}
        self.free_thread = threading.Thread(
            target=record_free, args=(sess, self._free_minutes(), self.free_stop, self.free_state), daemon=True
        )
        self.free_thread.start()
        self.screen("Calibrating…", "Hands away from the laptop. Stay quiet.", "", [])
        self._free_poll(self.token)

    def _free_poll(self, tok: int) -> None:
        if tok != self.token:
            return
        st = self.free_state
        phase = st.get("phase")
        sess = self.free_session
        if sess is not None and sess.dir is not None and not st.get("noted"):
            st["noted"] = True
            self._note_session("free", sess)
        if phase == "recording" and self.timer_win is None:
            self._show_timer()
        if self.timer_win is not None and phase == "recording":
            left = max(0.0, self._free_minutes() * 60 - st.get("elapsed_s", 0))
            idea = FREE_IDEAS[int(st.get("elapsed_s", 0) // 20) % len(FREE_IDEAS)]
            self.timer_win.lab.setText(f"EchoTouch recording\n{int(left // 60)}:{int(left % 60):02d} left")
            self.timer_win.idea.setText(f"Idea: {idea}")
        elif phase == "calibrating":
            self.hint.setText(st.get("text", ""))
        if phase == "done" or (self.free_thread is not None and not self.free_thread.is_alive()):
            self._free_done()
            return
        QTimer.singleShot(200, lambda: self._free_poll(tok))

    def _show_timer(self) -> None:
        w = QWidget(None, Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint)
        w.setWindowTitle("EchoTouch")
        w.setStyleSheet(f"background: {BG};")
        lay = QVBoxLayout(w)
        w.lab = _label(20, FG, bold=True)
        w.idea = _label(14, MUTED)
        btn = QPushButton("Stop early")
        btn.setStyleSheet(f"color: {FG}; background: #243039; padding: 6px; border-radius: 6px;")
        btn.clicked.connect(self.free_stop.set)
        lay.addWidget(w.lab)
        lay.addWidget(w.idea)
        lay.addWidget(btn)
        w.resize(360, 180)
        scr = QApplication.primaryScreen()
        if scr is not None:
            g = scr.availableGeometry()
            w.move(g.right() - 380, g.top() + 20)
        self.timer_win = w
        w.show()
        if self.ctx.windowed:
            self.hide()
        else:
            self.showNormal()  # leave the full-screen Space first, then hide
            QTimer.singleShot(800, lambda: self.timer_win is not None and self.hide())

    def _free_done(self) -> None:
        if self.timer_win is not None:
            self.timer_win.close()
            self.timer_win = None
        self._show_main()
        sess, st = self.free_session, self.free_state
        self.free_session = self.free_thread = None
        self._note_session("free", sess)
        status = (st.get("status") or sess.meta.get("status")) if sess.started else None
        if status in ("complete",) and sess.dir is not None:
            self._set_step("free", status="complete", session_id=sess.dir.name, duration_s=sess.meta.get("duration_s"))
            self._run_step()
        else:
            self._step_error("free", st.get("error") or "The recording was too short (stopped in the first 30 s).")

    # ---- the end -----------------------------------------------------------------------------------
    def _end_early(self) -> None:
        self._finish_visit("ended_early")

    def _finish_visit(self, status: str) -> None:
        v = self.visit
        self._restore_volume()
        if v is None:
            return self.close()
        v["status"] = status
        v["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        kit.save_visit(self.store, v)
        self.screen("Saving…", "Packing your recordings into one file.", "", [])
        QApplication.processEvents()
        try:
            path = kit.export_visit(self.store, v)
        except Exception as e:  # noqa: BLE001
            self.exit_code = 1
            return self.screen(
                "Couldn't create the file",
                repr(e),
                f"Your recordings are still in {self.store.root}. Send that folder instead.",
                [("space", "close", self.close)],
                color=WARN,
                auto="space",
            )
        v.setdefault("exports", []).append(path.name)
        kit.save_visit(self.store, v)
        mb = path.stat().st_size / 1e6
        print(f"\nExport: {path} ({mb:.1f} MB)", flush=True)
        self.export_path = path
        if not (self.ctx.sim or self.ctx.auto):
            subprocess.run(["open", "-R", str(path)], check=False)
        title = "All done. Thank you!" if status == "done" else "Saved. Thank you!"
        self.screen(
            title,
            f"Your recordings are in one file:\n{path.name}  ({mb:.0f} MB)\n\n"
            "Please send it back to the person who gave you this kit "
            "(AirDrop, Google Drive, WeTransfer, …). A Finder window shows where it is.",
            f"Folder: {path.parent}",
            [("space", "close", self.close)],
            color=GO if status == "done" else FG,
            auto="space",
        )

    def _restore_volume(self) -> None:
        vb = self.volume_before
        if vb and not self.ctx.sim:
            macos.set_volume(vb["volume"], muted=vb["muted"])
            self.volume_before = None

    def _show_main(self) -> None:
        if self.ctx.windowed:
            self.show()
        else:
            self.showFullScreen()
        self.raise_()
        self.activateWindow()

    # ---- quitting ----------------------------------------------------------------------------------
    def _shutdown(self) -> None:
        if self.shut_down:
            return
        self.shut_down = True
        self.token += 1
        if self.block_win is not None:
            self.block_win.abort_if_running()
            if self.visit and self.block_step:
                self._note_session(self.block_step, self.block_win.block)
        if self.free_thread is not None and self.free_thread.is_alive():
            self.free_stop.set()
            self.free_thread.join(timeout=10)
            if self.visit and self.free_session is not None:
                self._note_session("free", self.free_session)
        if self.timer_win is not None:
            self.timer_win.close()
        if self.visit:
            kit.save_visit(self.store, self.visit)
        self._restore_volume()

    def closeEvent(self, e) -> None:  # noqa: N802
        self._shutdown()
        e.accept()
        QApplication.instance().quit()


def run_session(ctx: SessionContext) -> int:
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)  # the main window hides during the free recording
    w = Wizard(ctx)
    if ctx.windowed:
        w.resize(1200, 800)
        w.show()
    else:
        w.showFullScreen()
    w.raise_()
    w.activateWindow()
    app.exec()
    return w.exit_code
