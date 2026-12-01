"""Quality control: which trials have exactly one clean motion event (PLAN.md §7)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from echotouch.collect.session import read_events, read_json, write_json
from echotouch.dsp.motion import MotionMonitor


def parse_trials(events: list[dict]) -> list[dict]:
    """Rebuild trials from the event log. A trial is valid if it was cued and ended, and was
    not redone or aborted."""
    trials: dict[str, dict] = {}
    order: list[str] = []
    for ev in events:
        t, tid = ev.get("type"), ev.get("trial_id")
        if t == "cue":
            trials[tid] = {
                "trial_id": tid,
                "label": ev.get("label"),
                "kind": ev.get("kind"),
                "prompt": ev.get("prompt"),
                "position": ev.get("position"),
                "redo_of": ev.get("redo_of"),
                "set_id": ev.get("set_id"),
                "rep": ev.get("rep"),
                "window_s": ev.get("window_s"),  # paced sets: the time until the next beep
                "cue_sample": ev["sample"],
                "end_sample": None,
                "redone": False,
                "aborted": False,
            }
            order.append(tid)
        elif t == "trial_end" and tid in trials:
            trials[tid]["end_sample"] = ev["sample"]
        elif t == "trial_aborted" and tid in trials:
            trials[tid]["aborted"] = True
        elif t == "redo" and tid in trials:
            trials[tid]["redone"] = True
    out = []
    for tid in order:
        tr = trials[tid]
        tr["valid"] = tr["end_sample"] is not None and not tr["redone"] and not tr["aborted"]
        out.append(tr)
    return out


def summarize(trials: list[dict], events: list[tuple[int, int, float]], fs: int, timing: dict, qc_cfg: dict) -> dict:
    win = int((timing["perform_s"] + qc_cfg["window_pad_s"]) * fs)
    per_trial = {}
    g = Counter()
    still = Counter()
    rand = Counter()
    flagged = []
    for tr in trials:
        if not tr["valid"]:
            continue
        a = tr["cue_sample"]
        w = int(tr["window_s"] * fs) if tr.get("window_s") else win
        n = sum(1 for (s, e, _) in events if s < a + w and e > a)
        per_trial[tr["trial_id"]] = n
        if tr["kind"] == "gesture":
            g["total"] += 1
            g["one" if n == 1 else ("zero" if n == 0 else "multi")] += 1
            if n != 1:
                flagged.append({"trial_id": tr["trial_id"], "label": tr["label"], "events": n})
        elif tr["kind"] in ("idle", "hover"):
            still["total"] += 1
            if n:
                still["moved"] += 1
                flagged.append({"trial_id": tr["trial_id"], "label": tr["kind"], "events": n})
        elif tr["kind"] == "random":
            rand["total"] += 1
            rand["detected"] += n > 0
    frac = g["one"] / g["total"] if g["total"] else None
    labels = Counter(tr["label"] for tr in trials if tr["valid"])
    return {
        "gesture_trials": g["total"],
        "gesture_single_event": g["one"],
        "gesture_no_event": g["zero"],
        "gesture_multi_event": g["multi"],
        "single_event_frac": frac,
        "target_frac": qc_cfg["target_single_event_frac"],
        "passed": bool(frac is not None and frac >= qc_cfg["target_single_event_frac"]),
        "still_trials": still["total"],
        "still_with_motion": still["moved"],
        "random_trials": rand["total"],
        "random_detected": rand["detected"],
        "valid_per_label": dict(sorted(labels.items())),
        "redone": sum(1 for t in trials if t["redone"]),
        "aborted": sum(1 for t in trials if t["aborted"]),
        "flagged": flagged,
        "events_per_trial": per_trial,
        "n_detected_events": len(events),
    }


def format_summary(q: dict, meta: dict | None = None) -> str:
    lines = []
    if q["gesture_trials"]:
        pct = 100 * q["single_event_frac"]
        mark = "PASS" if q["passed"] else "CHECK"
        lines.append(
            f"Gesture trials with exactly one motion event: {q['gesture_single_event']}/{q['gesture_trials']} "
            f"({pct:.0f}%)  [{mark}, target ≥ {100 * q['target_frac']:.0f}%]"
        )
        lines.append(f"  no event: {q['gesture_no_event']}   multiple events: {q['gesture_multi_event']}")
    if q["still_trials"]:
        lines.append(f"Still (idle/hover) trials with motion: {q['still_with_motion']}/{q['still_trials']}")
    if q["random_trials"]:
        lines.append(f"Random-motion trials that triggered the detector: {q['random_detected']}/{q['random_trials']}")
    lines.append(f"Redone: {q['redone']}   aborted: {q['aborted']}")
    if q["flagged"]:
        f = ", ".join(f"{x['trial_id']}({x['label']}:{x['events']})" for x in q["flagged"][:12])
        more = f" +{len(q['flagged']) - 12} more" if len(q["flagged"]) > 12 else ""
        lines.append(f"Flagged: {f}{more}")
    if meta:
        lines.append(
            f"Audio: {meta.get('duration_s', 0) / 60:.1f} min, xruns {meta.get('xruns', 0)}, "
            f"clipped blocks {meta.get('clipped_blocks', 0)}, floor {meta.get('floor_db') or float('nan'):.1f} dB"
        )
    return "\n".join(lines)


def detect_offline(session_dir: Path, qc_cfg: dict, chunk_s: float = 10.0) -> tuple[list, float | None]:
    """Re-run the motion detector over a saved recording, exactly as it ran live."""
    tx = read_json(session_dir / "tx.json")
    events = read_events(session_dir / "events.jsonl")
    fs = tx["fs"]
    mon = MotionMonitor(fs, [t["freq"] for t in tx["tones"]], qc_cfg)
    for ev in events:
        if ev["type"] == "static_reset":
            mon.reset_static_at(ev["sample"])
        elif ev["type"] == "floor_span":
            mon.set_floor_span(ev["start"], ev["end"])
    with sf.SoundFile(str(session_dir / "mic.flac")) as f:
        n0 = 0
        block = int(chunk_s * fs)
        while True:
            x = f.read(block, dtype="float64", always_2d=True)
            if len(x) == 0:
                break
            mon.process(np.ascontiguousarray(x[:, 0]), n0)
            n0 += len(x)
    return mon.events(), mon.floor_db


def run_offline_qc(session_dir: Path, collect_cfg: dict) -> tuple[dict, str]:
    meta = read_json(session_dir / "meta.json", {})
    events = read_events(session_dir / "events.jsonl")
    tx = read_json(session_dir / "tx.json")
    det, floor = detect_offline(session_dir, collect_cfg["qc"])
    q = summarize(parse_trials(events), det, tx["fs"], meta.get("timing", collect_cfg["timing"]), collect_cfg["qc"])
    q["floor_db"] = floor
    q["source"] = "offline"
    write_json(session_dir / "qc.json", q)
    return q, format_summary(q, meta)
