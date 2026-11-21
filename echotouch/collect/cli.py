"""EchoTouch data collection CLI.

  python -m echotouch.collect devices
  python -m echotouch.collect check
  python -m echotouch.collect participant add --owner
  python -m echotouch.collect block --participant P01 --room home-desk
  python -m echotouch.collect practice --participant P02 --room home-desk
  python -m echotouch.collect free --participant P01 --room home-desk --minutes 20
  python -m echotouch.collect status [--preset multi_day]
  python -m echotouch.collect qc <session_id>
  python -m echotouch.collect index
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from echotouch.config import data_root, load_collect, load_gestures, load_tones


def _store(cfg):
    from echotouch.collect.session import DataStore

    return DataStore(data_root(cfg))


def _add_audio_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--in-device", help="input device index or name substring (default: system default)")
    p.add_argument("--out-device", help="output device index or name substring (default: system default)")
    p.add_argument("--sim", action="store_true", help="simulated audio (pipeline test; excluded from status)")


def _add_session_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--participant", "-p", required=True, help="participant id, e.g. P01")
    p.add_argument("--room", "-r", required=True, help="short room name, e.g. home-desk, kitchen, office")
    p.add_argument("--placement", default="desk", choices=["desk", "lap", "other"])
    p.add_argument("--lid-angle", type=int, default=110, help="approximate lid angle in degrees")
    p.add_argument("--notes", default="")
    p.add_argument("--in-channels", type=int, help="input channels to record (default: all, max 4)")
    _add_audio_args(p)


def cmd_devices(args, cfg) -> int:
    import sounddevice as sd

    print(sd.query_devices())
    print("\nDefault (input, output):", sd.default.device)
    return 0


def cmd_check(args, cfg) -> int:
    from echotouch.collect.hwcheck import run_hwcheck

    rep = run_hwcheck(
        load_tones(),
        data_root(cfg) / "hwcheck",
        in_device=args.in_device,
        out_device=args.out_device,
        quiet_s=args.seconds,
        sim=args.sim,
    )
    return 0 if rep["verdict"]["go"] else 2


def cmd_participant(args, cfg) -> int:
    store = _store(cfg)
    if args.action == "add":
        pid = store.add_participant(args.handedness, args.owner, args.notes)
        print(f"Added {pid} ({'owner, ' if args.owner else ''}{args.handedness}-handed).")
        print("Keep any mapping from IDs to real names OUT of the data folder.")
    else:
        ps = store.participants()
        if not ps:
            print("No participants yet. Add yourself first: participant add --owner")
        for pid, p in sorted(ps.items()):
            print(f"{pid}  {'owner' if p.get('owner') else '     '}  {p.get('handedness')}  {p.get('notes', '')}")
    return 0


def _participant_or_exit(store, pid: str) -> tuple[str, dict]:
    pid = pid.upper()
    try:
        return pid, store.participant(pid)
    except KeyError as e:
        sys.exit(str(e))


def cmd_block(args, cfg, practice: bool = False) -> int:
    from echotouch.collect.block import BlockSession
    from echotouch.collect.protocol import build_trials, suggest_condition
    from echotouch.collect.session import slug
    from echotouch.collect.ui import run_block_ui

    store = _store(cfg)
    pid, _ = _participant_or_exit(store, args.participant)
    room = slug(args.room)
    conds = list(cfg["conditions"])
    if args.condition:
        cond = args.condition.upper()
        if cond not in cfg["conditions"]:
            sys.exit(f"unknown condition {cond}; choose from {conds}")
    else:
        cond = suggest_condition(store.sessions(), pid, room, conds)
    block_cfg = dict(cfg["block"])
    timing = dict(cfg["timing"])
    if args.reps:
        block_cfg["reps_per_gesture"] = args.reps
    if getattr(args, "quick", False):
        block_cfg.update(reps_per_gesture=1, idle_trials=1, hover_trials=1, random_motion_trials=2)
    seed = args.seed if args.seed is not None else int(np.random.SeedSequence().entropy % 2**31)
    trials = build_trials(load_gestures(), block_cfg, np.random.default_rng(seed), practice=practice)
    kind = "practice" if practice else "block"
    try:
        block = BlockSession(
            store=store,
            kind=kind,
            participant=pid,
            room=room,
            tone_cfg=load_tones(),
            collect_cfg=cfg,
            trials=trials,
            timing=timing,
            condition=cond,
            cond_cfg=cfg["conditions"][cond],
            tag=cond,
            meta_extra={
                "placement": args.placement,
                "lid_angle_deg": args.lid_angle,
                "notes": args.notes,
                "seed": seed,
                "block_cfg": block_cfg,
            },
            in_device=args.in_device,
            out_device=args.out_device,
            in_channels=args.in_channels,
            sim=args.sim,
            seed=seed,
        )
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Audio setup failed: {e}\nRun `python -m echotouch.collect devices` and pass --in-device/--out-device.")
    c = cfg["conditions"][cond]
    header = f"{pid} · {room} · {kind} · condition {cond}: {c['distance']} ({c['distance_cm']} cm), {c['background']}"
    print(header)
    print(f"{len(trials)} trials, ~{len(trials) * (timing['countdown_s'] + timing['perform_s'] + timing['rest_s']) / 60:.1f} min")
    return run_block_ui(block, header, auto=args.auto, windowed=args.windowed)


def cmd_free(args, cfg) -> int:
    from echotouch.collect.free import run_free
    from echotouch.collect.session import LiveSession, slug

    store = _store(cfg)
    pid, _ = _participant_or_exit(store, args.participant)
    try:
        session = LiveSession(
            store=store,
            kind="free",
            participant=pid,
            room=slug(args.room),
            tone_cfg=load_tones(),
            collect_cfg=cfg,
            meta_extra={
                "activity": args.activity,
                "planned_minutes": args.minutes,
                "placement": args.placement,
                "lid_angle_deg": args.lid_angle,
                "notes": args.notes,
            },
            in_device=args.in_device,
            out_device=args.out_device,
            in_channels=args.in_channels,
            sim=args.sim,
        )
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Audio setup failed: {e}")
    meta = run_free(session, args.minutes, log_inputs=not args.no_input_log)
    return 0 if meta.get("status") == "complete" else 1


def cmd_status(args, cfg) -> int:
    from echotouch.collect.status import coverage_report

    preset = args.preset or cfg["default_preset"]
    if preset not in cfg["presets"]:
        sys.exit(f"unknown preset {preset}; choose from {list(cfg['presets'])}")
    print(coverage_report(_store(cfg), cfg, load_gestures(), preset, include_sim=args.include_sim))
    return 0


def cmd_qc(args, cfg) -> int:
    from echotouch.collect.qc import run_offline_qc

    store = _store(cfg)
    targets = store.session_dirs() if args.session == "all" else [store.sessions_dir / args.session]
    for d in targets:
        if not (d / "mic.flac").exists():
            print(f"{d.name}: no audio")
            continue
        _, text = run_offline_qc(d, cfg)
        print(f"== {d.name}\n{text}\n")
    return 0


def cmd_index(args, cfg) -> int:
    from pathlib import Path

    from echotouch.collect.status import write_index

    store = _store(cfg)
    out = Path(args.out) if args.out else store.root / "index.csv"
    n = write_index(store, out, include_sim=args.include_sim)
    print(f"Wrote {n} trials to {out}")
    return 0


def main(argv=None) -> int:
    cfg = load_collect()
    ap = argparse.ArgumentParser(prog="python -m echotouch.collect", description="EchoTouch data collection")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("devices", help="list audio devices")

    p = sub.add_parser("check", help="hardware check (Phase 0 gate)")
    p.add_argument("--seconds", type=float, default=20.0, help="length of the still/quiet probe segment")
    _add_audio_args(p)

    p = sub.add_parser("participant", help="add or list participants")
    p.add_argument("action", choices=["add", "list"])
    p.add_argument("--owner", action="store_true", help="the person running the project (records extra blocks)")
    p.add_argument("--handedness", choices=["right", "left"], default="right")
    p.add_argument("--notes", default="", help="e.g. 'large hands'; never a real name")

    for name, help_ in (("block", "record one gesture block"), ("practice", "practice run (1 rep each, not training data)")):
        p = sub.add_parser(name, help=help_)
        _add_session_args(p)
        p.add_argument("--condition", "-c", help="A/B/C (default: scheduler picks)")
        p.add_argument("--reps", type=int, help="override reps per gesture")
        p.add_argument("--seed", type=int)
        p.add_argument("--windowed", action="store_true", help="window instead of full screen")
        p.add_argument("--auto", action="store_true", help=argparse.SUPPRESS)
        if name == "block":
            p.add_argument("--quick", action="store_true", help="1 rep per class (pipeline test)")

    p = sub.add_parser("free", help="record free activity (negatives)")
    _add_session_args(p)
    p.add_argument("--minutes", type=float, default=5.0)
    p.add_argument("--activity", default="normal laptop use", help="what the person is doing")
    p.add_argument("--no-input-log", action="store_true", help="don't log key/trackpad activity")

    p = sub.add_parser("status", help="coverage vs targets, and what to record next")
    p.add_argument("--preset", choices=list(cfg["presets"]))
    p.add_argument("--include-sim", action="store_true", help=argparse.SUPPRESS)

    p = sub.add_parser("qc", help="re-run QC on a saved session (or 'all')")
    p.add_argument("session")

    p = sub.add_parser("index", help="write a CSV index of all trials")
    p.add_argument("--out")
    p.add_argument("--include-sim", action="store_true", help=argparse.SUPPRESS)

    args = ap.parse_args(argv)
    handlers = {
        "devices": cmd_devices,
        "check": cmd_check,
        "participant": cmd_participant,
        "block": cmd_block,
        "practice": lambda a, c: cmd_block(a, c, practice=True),
        "free": cmd_free,
        "status": cmd_status,
        "qc": cmd_qc,
        "index": cmd_index,
    }
    return handlers[args.cmd](args, cfg)
