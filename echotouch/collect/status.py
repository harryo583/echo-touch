"""Coverage report against a preset's targets, next-step suggestions, and the trial index."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

from echotouch.collect.protocol import suggest_condition
from echotouch.collect.qc import parse_trials
from echotouch.collect.session import DataStore, read_events, read_json

USABLE = ("complete", "aborted")


def _load(store: DataStore, include_sim: bool = False) -> tuple[list[dict], dict[str, list[dict]]]:
    sessions = [
        s for s in store.sessions() if s.get("kind") in ("block", "free") and (include_sim or not s.get("sim"))
    ]
    trials = {}
    for s in sessions:
        if s["kind"] == "block":
            trials[s["session_id"]] = parse_trials(read_events(s["_dir"] / "events.jsonl"))
    return sessions, trials


def coverage_report(
    store: DataStore, collect_cfg: dict, gestures_cfg: dict, preset_name: str, include_sim: bool = False
) -> str:
    preset = collect_cfg["presets"][preset_name]
    conds = list(collect_cfg["conditions"])
    participants = store.participants()
    sessions, trials = _load(store, include_sim)
    usable = [s for s in sessions if s.get("status") in USABLE]
    blocks = [s for s in usable if s["kind"] == "block"]
    # Session-kit blocks use their own condition names (near_quiet, …): show those too.
    all_conds = conds + sorted({s.get("condition") for s in blocks if s.get("condition") and s.get("condition") not in conds})
    frees = [s for s in usable if s["kind"] == "free"]
    crashed = [s for s in sessions if s.get("status") == "recording"]

    per_label = Counter()
    per_label_people: dict[str, set] = defaultdict(set)
    for s in blocks:
        for t in trials.get(s["session_id"], []):
            if t["valid"]:
                key = t["label"] if t["kind"] == "gesture" else f"none:{t['kind']}"
                per_label[key] += 1
                per_label_people[key].add(s["participant"])
    rooms = Counter(s["room"] for s in blocks)
    free_min = sum(s.get("duration_s", 0) for s in frees) / 60

    out = [f"Preset: {preset_name}: {preset['description']}", ""]
    out.append(f"Participants ({len(participants)}/{preset['min_participants']}):")
    todo = []
    for pid, p in sorted(participants.items()):
        pb = [s for s in blocks if s["participant"] == pid]
        target = preset["owner_blocks"] if p.get("owner") else preset["blocks_per_participant"]
        cc = Counter(s.get("condition") for s in pb)
        prooms = sorted({s["room"] for s in pb})
        pf = sum(s.get("duration_s", 0) for s in frees if s["participant"] == pid) / 60
        tag = "owner" if p.get("owner") else (p.get("tag_name") or "")[:10]
        out.append(
            f"  {pid} {tag:10} {p.get('handedness', '?'):5}  blocks {len(pb)}/{target}"
            f"{' ✓' if len(pb) >= target else ''}   conditions "
            + (" ".join(f"{c}×{cc[c]}" for c in all_conds if cc[c]) or "-")
            + f"   rooms {', '.join(prooms) or '-'}   free {pf:.1f} min"
        )
        kit_person = p.get("source") == "session"
        if len(pb) < target and kit_person:
            todo.append(f"{pid}: {target - len(pb)} more block(s): ask them to run the kit again and continue")
        elif len(pb) < target and preset.get("protocol") == "session":
            todo.append(
                f"{pid}: {target - len(pb)} more block(s)\n"
                f"      python -m echotouch.collect session --participant {pid}"
            )
        elif len(pb) < target:
            # Prefer a room this person hasn't used yet when the dataset still needs rooms.
            need_room = len(rooms) < preset["min_rooms"] or (p.get("owner") and len(prooms) < preset["min_rooms"])
            last_room = pb[-1]["room"] if pb else "<room>"
            room_hint = "a NEW room" if need_room and pb else f"room '{last_room}'"
            nxt = suggest_condition(sessions, pid, last_room if not need_room else "__new__", conds)
            todo.append(
                f"{pid}: {target - len(pb)} more block(s). Next: condition {nxt} in {room_hint}\n"
                f"      python -m echotouch.collect block --participant {pid} --room <room>"
            )
        need_free = preset["free_minutes_per_participant"]
        if need_free and pf < need_free and not p.get("owner") and not kit_person:
            todo.append(
                f"{pid}: {need_free - pf:.0f} min of free activity\n"
                f"      python -m echotouch.collect free --participant {pid} --room <room> --minutes {need_free:g}"
            )
    missing = preset["min_participants"] - len(participants)
    if missing > 0:
        todo.append(f"Recruit {missing} more participant(s): python -m echotouch.collect participant add")

    out.append("")
    out.append(f"Rooms ({len(rooms)}/{preset['min_rooms']}): " + (", ".join(f"{r} ({n})" for r, n in rooms.items()) or "-"))
    if len(rooms) < preset["min_rooms"]:
        todo.append(f"Record in {preset['min_rooms'] - len(rooms)} more room(s)")

    tgt = preset["target_trials_per_class"]
    out.append("")
    out.append(f"Valid trials per class (target {tgt} per gesture; people in brackets):")
    only = preset.get("gestures")
    for g in gestures_cfg["gestures"]:
        if only and g["id"] not in only and not per_label[g["id"]]:
            continue
        n = per_label[g["id"]]
        out.append(f"  T{g['tier']} {g['id']:12} {n:4}  [{len(per_label_people[g['id']])}]{'  ✓' if n >= tgt else ''}")
    for k in ("idle", "hover", "random"):
        out.append(f"     none:{k:8} {per_label['none:' + k]:4}")

    out.append("")
    out.append(f"Free-activity audio: {free_min:.1f}/{preset['free_minutes_total']} min")
    if free_min < preset["free_minutes_total"]:
        todo.append(
            f"{preset['free_minutes_total'] - free_min:.0f} more min of free activity (any participant, spread over rooms)"
        )

    bad_qc = []
    for s in blocks:
        q = read_json(s["_dir"] / "qc.json", {})
        if q.get("single_event_frac") is not None and not q.get("passed"):
            bad_qc.append(f"{s['session_id']} ({100 * q['single_event_frac']:.0f}%)")
    if bad_qc:
        out.append("Blocks below the QC target: " + ", ".join(bad_qc))
    if crashed:
        out.append(
            "Sessions that never finished (crash?); their audio is still readable: "
            + ", ".join(s["session_id"] for s in crashed)
        )
    out.append("")
    out.append("Next steps:" if todo else "All targets for this preset are met.")
    out += [f"  - {t}" for t in todo]
    return "\n".join(out)


INDEX_FIELDS = [
    "session_id", "participant", "owner", "handedness", "room", "condition", "distance", "background",
    "placement", "lid_angle_deg", "visit_id", "session_tag", "mac_model", "trial_id", "label", "kind", "prompt", "position", "redo_of",
    "set_id", "rep", "window_s", "cue_sample", "end_sample", "valid", "qc_events", "usable", "exclude_reason",
    "session_status", "fs",
]


def write_index(store: DataStore, path: Path, include_sim: bool = False) -> int:
    sessions, trials = _load(store, include_sim)
    n = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        for s in sessions:
            if s["kind"] != "block" or s.get("status") not in USABLE:
                continue
            q = read_json(s["_dir"] / "qc.json", {}) or {}
            ept = q.get("events_per_trial", {})
            excl = (read_json(s["_dir"] / "verify.json", {}) or {}).get("excluded_trials", {})
            for t in trials[s["session_id"]]:
                w.writerow(
                    {
                        **{k: s.get(k) for k in ("session_id", "participant", "owner", "handedness", "room",
                                                 "condition", "distance", "background", "placement",
                                                 "lid_angle_deg", "visit_id", "session_tag", "fs")},
                        "mac_model": (s.get("machine") or {}).get("mac_model"),
                        **{k: t.get(k) for k in ("trial_id", "label", "kind", "prompt", "position", "redo_of",
                                                 "set_id", "rep", "window_s", "cue_sample", "end_sample", "valid")},
                        "qc_events": ept.get(t["trial_id"]),
                        "usable": bool(t["valid"]) and t["trial_id"] not in excl,
                        "exclude_reason": excl.get(t["trial_id"]) or ("" if t["valid"] else "redone/aborted"),
                        "session_status": s.get("status"),
                    }
                )
                n += 1
    return n
