"""Trial lists for a block, and which condition to record next (scales from 1 to N people)."""

from __future__ import annotations

from collections import Counter

import numpy as np


def select_gestures(gestures_cfg: dict, ids: list[str] | None) -> dict:
    """A copy of the gesture config restricted to `ids` (in config order). None = all."""
    if not ids:
        return gestures_cfg
    known = {g["id"] for g in gestures_cfg["gestures"]}
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise ValueError(f"unknown gesture ids {unknown}; known: {sorted(known)}")
    out = dict(gestures_cfg)
    out["gestures"] = [g for g in gestures_cfg["gestures"] if g["id"] in ids]
    return out


def build_trials(gestures_cfg: dict, block_cfg: dict, rng: np.random.Generator, practice: bool = False) -> list[dict]:
    """Randomised trials for one block.

    Every gesture gets `reps_per_gesture` trials, with start positions balanced across
    left/centre/right. Then come idle, hover and random-motion ("none") trials. The order
    is shuffled, and consecutive repeats of the same label are avoided where possible.
    """
    reps = 1 if practice else int(block_cfg["reps_per_gesture"])
    positions = list(block_cfg.get("positions") or ["centre"])
    trials: list[dict] = []
    for g in gestures_cfg["gestures"]:
        pos = []
        while len(pos) < reps:
            p = positions[:]
            rng.shuffle(p)
            pos += p
        for i in range(reps):
            trials.append(
                {
                    "label": g["id"],
                    "kind": "gesture",
                    "prompt": g["id"],
                    "display": g["display"],
                    "instruction": g["instruction"],
                    "position": pos[i],
                    "tier": g.get("tier"),
                }
            )
    if not practice:
        nc = gestures_cfg["none_classes"]
        for kind in ("idle", "hover"):
            for _ in range(int(block_cfg.get(f"{kind}_trials", 0))):
                trials.append(
                    {
                        "label": "none",
                        "kind": kind,
                        "prompt": kind,
                        "display": nc[kind]["display"],
                        "instruction": nc[kind]["instruction"],
                        "position": "centre" if kind == "hover" else None,
                    }
                )
        prompts = list(gestures_cfg["random_motion_prompts"])
        n_rand = int(block_cfg.get("random_motion_trials", 0))
        chosen: list[dict] = []
        while len(chosen) < n_rand:
            batch = prompts[:]
            rng.shuffle(batch)
            chosen += batch
        for p in chosen[:n_rand]:
            trials.append(
                {
                    "label": "none",
                    "kind": "random",
                    "prompt": p["id"],
                    "display": "Do this",
                    "instruction": p["text"],
                    "position": None,
                }
            )
    order = _shuffle_no_repeats([t["label"] if t["kind"] == "gesture" else t["kind"] for t in trials], rng)
    trials = [trials[i] for i in order]
    for i, t in enumerate(trials):
        t["trial_id"] = f"t{i:03d}"
    return trials


def _shuffle_no_repeats(keys: list[str], rng: np.random.Generator, tries: int = 200) -> list[int]:
    best, best_score = None, None
    for _ in range(tries):
        idx = list(rng.permutation(len(keys)))
        score = sum(keys[idx[i]] == keys[idx[i - 1]] for i in range(1, len(idx)))
        if best_score is None or score < best_score:
            best, best_score = idx, score
            if score == 0:
                break
    return [int(i) for i in best]


def participant_rotation(pid: str) -> int:
    digits = "".join(c for c in pid if c.isdigit())
    return int(digits) - 1 if digits else 0


def suggest_condition(sessions: list[dict], pid: str, room: str, conditions: list[str]) -> str:
    """Next condition for this participant in this room.

    Picks the condition this person has done least often. Ties go to one not yet recorded
    in this room (spreading conditions across rooms), then to a per-participant rotation
    (counterbalances order across people).
    """
    done = [
        s
        for s in sessions
        if s.get("kind") == "block" and s.get("participant") == pid and s.get("status") in ("complete", "aborted")
    ]
    counts = Counter(s.get("condition") for s in done)
    in_room = {s.get("condition") for s in done if s.get("room") == room}
    r = participant_rotation(pid) % len(conditions)
    order = conditions[r:] + conditions[:r]
    return min(order, key=lambda c: (counts[c], c in in_room, order.index(c)))
