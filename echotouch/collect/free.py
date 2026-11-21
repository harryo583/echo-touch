"""Free-activity ("life") recordings: the probe runs while the person uses the laptop
normally. Used for hard negatives and for measuring false activations per hour."""

from __future__ import annotations

import signal
import threading
import time

from echotouch.collect.session import LiveSession, write_json


def record_free(
    session: LiveSession,
    minutes: float,
    stop: threading.Event,
    state: dict | None = None,
    input_logger=None,
    progress=None,
) -> dict:
    """Start, calibrate, record for `minutes` (or until `stop` is set), finish.

    `state` is updated for a UI to poll: phase (calibrating/recording/done), text, elapsed_s,
    status, error. `progress(elapsed_s)` is called about every 30 s. Safe to run in a thread.
    """
    state = state if state is not None else {}
    state.update(phase="calibrating", elapsed_s=0.0)
    session.start()
    status = "complete"
    t0 = None
    try:
        if input_logger is not None:
            input_logger.start()
        session.calibrate(state)
        if state.get("error"):
            raise RuntimeError(state["error"])
        session.log.log("free_start", planned_minutes=minutes)
        state["phase"] = "recording"
        t0 = time.monotonic()
        next_report = 30.0
        while not stop.is_set():
            el = time.monotonic() - t0
            state["elapsed_s"] = el
            if el >= minutes * 60:
                break
            if session.recorder.error:
                raise RuntimeError(f"audio writer failed: {session.recorder.error!r}")
            if progress and el >= next_report:
                progress(el)
                next_report += 30.0
            time.sleep(0.2)
        if stop.is_set():
            # Stopped early: keep it if there's a useful amount of audio.
            status = "complete" if t0 is not None and time.monotonic() - t0 > 30 else "aborted"
        session.log.log("free_end")
    except Exception as e:  # noqa: BLE001
        state["error"] = repr(e)
        status = "aborted"
    finally:
        if input_logger is not None:
            input_logger.stop()
        meta = session.finish(status)
    n_ev = len(session.monitor.events())
    mins = meta.get("duration_s", 0) / 60
    meta["motion_events"] = n_ev
    meta["motion_events_per_min"] = round(n_ev / mins, 2) if mins else None
    if input_logger is not None:
        meta["input_counts"] = input_logger.counts
    write_json(session.dir / "meta.json", meta)
    state.update(phase="done", status=status)
    return meta


def run_free(session: LiveSession, minutes: float, log_inputs: bool = True) -> dict:
    """CLI front end: prints progress, Ctrl+C stops early."""
    stop = threading.Event()
    old = signal.signal(signal.SIGINT, lambda *_: stop.set())
    il = None
    if log_inputs:
        from echotouch.collect.input_logger import InputLogger

        il = _LazyInputLogger(session, InputLogger)
    state: dict = {}

    def progress(el):
        n_ev = len(session.monitor.events())
        keys = il.counts.get("key", 0) if il else 0
        print(f"  {el / 60:4.1f}/{minutes:g} min   motion events: {n_ev}   key presses: {keys}", flush=True)

    print("Calibrating (~16 s): keep your hands away from the laptop and stay quiet…", flush=True)
    watcher = threading.Thread(target=_announce, args=(state, minutes, il), daemon=True)
    watcher.start()
    try:
        meta = record_free(session, minutes, stop, state, input_logger=il, progress=progress)
    finally:
        signal.signal(signal.SIGINT, old)
    if state.get("error"):
        print(f"Error: {state['error']}", flush=True)
    mins = meta.get("duration_s", 0) / 60
    print(
        f"\nSaved {session.dir}\n{mins:.1f} min, {meta['motion_events']} raw motion events "
        f"({meta['motion_events_per_min']}/min; SoundWave measured 2.5/min at home, 6/min in a café), "
        f"status {meta.get('status')}.",
        flush=True,
    )
    return meta


def _announce(state: dict, minutes: float, il) -> None:
    while state.get("phase") == "calibrating" or not state:
        time.sleep(0.1)
    if state.get("phase") != "recording":
        return
    if il is not None and il.inner is not None:
        time.sleep(0.5)
        if il.inner.trusted is False or not il.inner.alive:
            print(
                "WARNING: keyboard/trackpad logging is not working. Grant Input Monitoring to your "
                "terminal app (System Settings → Privacy & Security), or run with --no-input-log.",
                flush=True,
            )
    print(
        f"\nRecording free activity for {minutes:g} min. Use the laptop normally: type, browse, talk, "
        "drink, reach for things.\nDon't make deliberate gestures. Press Ctrl+C to stop early.\n",
        flush=True,
    )


class _LazyInputLogger:
    """InputLogger needs the session's log and recorder, which exist only after start()."""

    def __init__(self, session: LiveSession, cls):
        self.session, self.cls, self.inner = session, cls, None

    def start(self):
        self.inner = self.cls(self.session.log, self.session.recorder)
        self.inner.start()

    def stop(self):
        if self.inner is not None:
            self.inner.stop()

    @property
    def counts(self):
        return self.inner.counts if self.inner else {}
