from collections import Counter

import numpy as np

from echotouch.collect.protocol import build_trials, suggest_condition
from echotouch.collect.qc import parse_trials, summarize
from echotouch.config import load_collect, load_gestures


def test_block_composition():
    cfg, g = load_collect(), load_gestures()
    b = cfg["block"]
    trials = build_trials(g, b, np.random.default_rng(1))
    n_g = len(g["gestures"]) * b["reps_per_gesture"]
    assert len(trials) == n_g + b["idle_trials"] + b["hover_trials"] + b["random_motion_trials"]
    c = Counter(t["label"] for t in trials if t["kind"] == "gesture")
    assert set(c.values()) == {b["reps_per_gesture"]}
    for gid in c:
        pos = Counter(t["position"] for t in trials if t["label"] == gid)
        assert max(pos.values()) - min(pos.values()) <= 1
    assert len({t["trial_id"] for t in trials}) == len(trials)
    keys = [t["label"] if t["kind"] == "gesture" else t["kind"] for t in trials]
    assert sum(a == b for a, b in zip(keys, keys[1:])) <= 1


def test_practice_is_one_rep_of_gestures_only():
    g = load_gestures()
    trials = build_trials(g, load_collect()["block"], np.random.default_rng(0), practice=True)
    assert len(trials) == len(g["gestures"]) and all(t["kind"] == "gesture" for t in trials)


def test_scheduler_balances_and_rotates():
    conds = ["A", "B", "C"]
    assert suggest_condition([], "P01", "x", conds) == "A"
    assert suggest_condition([], "P02", "x", conds) == "B"
    assert suggest_condition([], "P03", "x", conds) == "C"
    sessions = []
    seen = []
    for room in ["home", "home", "home", "kitchen", "kitchen", "kitchen"]:
        c = suggest_condition(sessions, "P01", room, conds)
        seen.append((room, c))
        sessions.append({"kind": "block", "participant": "P01", "room": room, "condition": c, "status": "complete"})
    assert Counter(c for _, c in seen) == {"A": 2, "B": 2, "C": 2}
    assert {c for r, c in seen if r == "kitchen"} == {"A", "B", "C"}


def test_parse_trials_and_qc():
    ev = [
        {"type": "cue", "trial_id": "t000", "label": "tap", "kind": "gesture", "sample": 1000},
        {"type": "trial_end", "trial_id": "t000", "sample": 2000},
        {"type": "cue", "trial_id": "t001", "label": "push", "kind": "gesture", "sample": 100000},
        {"type": "trial_end", "trial_id": "t001", "sample": 200000},
        {"type": "redo", "trial_id": "t001", "sample": 200100},
        {"type": "cue", "trial_id": "t001r1", "label": "push", "kind": "gesture", "sample": 300000, "redo_of": "t001"},
        {"type": "trial_end", "trial_id": "t001r1", "sample": 400000},
        {"type": "cue", "trial_id": "t002", "label": "none", "kind": "idle", "sample": 500000},
        {"type": "trial_end", "trial_id": "t002", "sample": 600000},
        {"type": "cue", "trial_id": "t003", "label": "pull", "kind": "gesture", "sample": 700000},
        {"type": "trial_aborted", "trial_id": "t003", "sample": 700500},
    ]
    trials = parse_trials(ev)
    assert [t["valid"] for t in trials] == [True, False, True, True, False]
    cfg = load_collect()
    q = summarize(trials, [(20000, 30000, 30.0), (320000, 330000, 25.0)], 48000, cfg["timing"], cfg["qc"])
    assert q["gesture_trials"] == 2 and q["gesture_single_event"] == 2 and q["passed"]
    assert q["still_trials"] == 1 and q["still_with_motion"] == 0
    assert q["valid_per_label"] == {"none": 1, "push": 1, "tap": 1}
