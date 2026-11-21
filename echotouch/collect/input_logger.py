"""Global keyboard/trackpad activity logger for free-activity recordings.

Runs pynput in a child process, so that if pynput crashes (it is fragile on recent
macOS), the recording carries on. The child prints time.monotonic() timestamps, which the
parent maps to sample indices on the recording clock. time.monotonic() is system-wide on
macOS, so the two processes agree on it.

Privacy: only the *fact* of a key press is logged, never which key.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time

from echotouch.config import ROOT


def _child() -> None:
    from pynput import keyboard, mouse

    last: dict[str, float] = {}
    lock = threading.Lock()

    def emit(kind: str, min_gap: float = 0.0) -> None:
        t = time.monotonic()
        with lock:
            if min_gap and t - last.get(kind, 0.0) < min_gap:
                return
            last[kind] = t
            sys.stdout.write(json.dumps({"t": t, "type": kind}) + "\n")
            sys.stdout.flush()

    kb = keyboard.Listener(on_press=lambda k: emit("key"))
    ms = mouse.Listener(
        on_click=lambda x, y, b, pressed: emit("click") if pressed else None,
        on_scroll=lambda x, y, dx, dy: emit("scroll", 0.1),
        on_move=lambda x, y: emit("mouse_move", 0.2),
    )
    kb.start()
    ms.start()
    time.sleep(0.5)
    trusted = getattr(kb, "IS_TRUSTED", True)
    sys.stdout.write(json.dumps({"t": time.monotonic(), "type": "logger_ready", "trusted": bool(trusted)}) + "\n")
    sys.stdout.flush()
    kb.join()


class InputLogger:
    def __init__(self, log, recorder):
        self.log = log
        self.recorder = recorder
        self.proc: subprocess.Popen | None = None
        self.counts = {"key": 0, "click": 0, "scroll": 0, "mouse_move": 0}
        self.trusted: bool | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "echotouch.collect.input_logger"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            cwd=str(ROOT),
        )
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        assert self.proc and self.proc.stdout
        for line in self.proc.stdout:
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = m.get("type")
            if kind == "logger_ready":
                self.trusted = m.get("trusted")
                self.log.log("input_logger_ready", trusted=self.trusted)
                continue
            if kind in self.counts:
                self.counts[kind] += 1
                self.log.log(kind, sample=self.recorder.sample_at(m["t"]), source="pynput")
        code = self.proc.poll()
        if code not in (None, 0, -15):
            self.log.log("input_logger_died", returncode=code)

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    @property
    def alive(self) -> bool:
        return bool(self.proc and self.proc.poll() is None)


if __name__ == "__main__":
    _child()
