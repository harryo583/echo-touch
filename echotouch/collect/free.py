"""Free-activity ("life") recordings: the probe runs while the person uses the laptop
normally. Used for hard negatives and for measuring false activations per hour."""

from __future__ import annotations

import signal
import time

from echotouch.collect.input_logger import InputLogger
from echotouch.collect.session import LiveSession, write_json


def run_free(session: LiveSession, minutes: float, log_inputs: bool = True) -> dict:
    session.start()
    il = None
    stop = {"flag": False}

    def _sigint(signum, frame):
        stop["flag"] = True

    old = signal.signal(signal.SIGINT, _sigint)
    status = "complete"
    try:
        if log_inputs:
            il = InputLogger(session.log, session.recorder)
            il.start()
        print("Calibrating (~16 s): keep your hands away from the laptop and stay quiet…", flush=True)
        st: dict = {}
        session.calibrate(st)
        if st.get("error"):
            raise RuntimeError(st["error"])
        if il is not None:
            time.sleep(0.5)
            if il.trusted is False or not il.alive:
                print(
                    "WARNING: keyboard/trackpad logging is not working. Grant Input Monitoring to your "
                    "terminal app (System Settings → Privacy & Security), or run with --no-input-log.",
                    flush=True,
                )
        session.log.log("free_start", planned_minutes=minutes)
        print(
            f"\nRecording free activity for {minutes:g} min. Use the laptop normally: type, browse, talk, "
            "drink, reach for things.\nDon't make deliberate gestures. Press Ctrl+C to stop early.\n",
            flush=True,
        )
        t0 = time.monotonic()
        next_report = 30.0
        while not stop["flag"]:
            el = time.monotonic() - t0
            if el >= minutes * 60:
                break
            if session.recorder.error:
                raise RuntimeError(f"audio writer failed: {session.recorder.error!r}")
            if el >= next_report:
                n_ev = len(session.monitor.events())
                keys = il.counts["key"] if il else 0
                print(f"  {el / 60:4.1f}/{minutes:g} min   motion events: {n_ev}   key presses: {keys}", flush=True)
                next_report += 30.0
            time.sleep(0.2)
        if stop["flag"]:
            status = "complete" if time.monotonic() - t0 > 30 else "aborted"
        session.log.log("free_end")
    except Exception as e:  # noqa: BLE001
        print(f"Error: {e!r}", flush=True)
        status = "aborted"
    finally:
        signal.signal(signal.SIGINT, old)
        if il is not None:
            il.stop()
        meta = session.finish(status)
    n_ev = len(session.monitor.events())
    mins = meta.get("duration_s", 0) / 60
    meta["motion_events"] = n_ev
    meta["motion_events_per_min"] = round(n_ev / mins, 2) if mins else None
    if il is not None:
        meta["input_counts"] = il.counts
    write_json(session.dir / "meta.json", meta)
    print(
        f"\nSaved {session.dir}\n{mins:.1f} min, {n_ev} raw motion events "
        f"({meta['motion_events_per_min']}/min; SoundWave measured 2.5/min at home, 6/min in a café), "
        f"status {status}.",
        flush=True,
    )
    return meta
