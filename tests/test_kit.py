import json
import re
import zipfile
from collections import Counter

import numpy as np
import pytest

from echotouch.collect import kit
from echotouch.collect.protocol import build_trials, select_gestures
from echotouch.collect.session import DataStore, random_participant_id, write_json
from echotouch.config import load_collect, load_gestures


def _fake_visit(store: DataStore, pid: str) -> dict:
    store.add_participant("right", owner=False, pid=pid, extra={"source": "session"})
    v = kit.new_visit(store, pid, f"{pid.lower()}-bedroom", ["near_quiet", "mid_music", "far_room"], {"sim": True})
    for step in kit.visit_steps(3):
        sid = f"20260101-000000_{pid}_{step}"
        d = store.sessions_dir / sid
        d.mkdir(parents=True)
        (d / "mic.flac").write_bytes(b"fLaC" + bytes(range(256)) * 10)
        (d / "events.jsonl").write_text('{"type":"session_start","sample":0}\n')
        write_json(d / "meta.json", {"session_id": sid, "participant": pid, "kind": "block", "status": "complete"})
        v["steps"][step] = {"status": "complete", "session_id": sid, "all_sessions": [sid]}
    v["status"] = "done"
    kit.save_visit(store, v)
    return v


def test_random_ids_are_safe_names():
    ids = {random_participant_id() for _ in range(200)}
    assert all(re.fullmatch(r"F-[A-HJ-NP-Z2-9]{4}", i) for i in ids)
    assert len(ids) > 190


def test_session_protocol_is_balanced():
    cfg, g = load_collect(), load_gestures()
    s = cfg["session"]
    gcfg = select_gestures(g, s["gestures"])
    trials = build_trials(gcfg, s["block"], np.random.default_rng(3))
    c = Counter(t["label"] for t in trials if t["kind"] == "gesture")
    assert set(c) == set(s["gestures"]) and set(c.values()) == {s["block"]["reps_per_gesture"]}
    n_none = sum(1 for t in trials if t["label"] == "none")
    assert n_none == s["block"]["idle_trials"] + s["block"]["hover_trials"] + s["block"]["random_motion_trials"]
    per_trial = sum(cfg["timing"].values())
    assert 4 <= len(trials) * per_trial / 60 <= 6  # ~5 min per block
    with pytest.raises(ValueError):
        select_gestures(g, ["tap", "nope"])


def test_export_import_roundtrip(tmp_path):
    friend = DataStore(tmp_path / "friend")
    v = _fake_visit(friend, "F-ABCD")
    z = kit.export_visit(friend, v, tmp_path / "out")
    main = DataStore(tmp_path / "main")
    main.add_participant("right", owner=True)
    r = kit.import_export(main, z)
    assert r["participant_added"] and len(r["added"]) == 6 and not r["skipped"]
    assert "F-ABCD" in main.participants() and "P01" in main.participants()
    assert len(main.session_dirs()) == 6
    assert (main.visits_dir / f"{v['visit_id']}.json").exists()
    meta = json.loads((main.session_dirs()[0] / "meta.json").read_text())
    assert meta["imported"]["from"] == z.name
    # Importing the same file again changes nothing.
    r2 = kit.import_export(main, z)
    assert not r2["added"] and len(r2["skipped"]) == 6


def test_import_rejects_tampering_and_bad_paths(tmp_path):
    friend = DataStore(tmp_path / "friend")
    v = _fake_visit(friend, "F-WXYZ")
    z = kit.export_visit(friend, v, tmp_path / "out")
    main = DataStore(tmp_path / "main")

    # Corrupted file.
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(z) as src, zipfile.ZipFile(bad, "w") as dst:
        for n in src.namelist():
            data = src.read(n)
            if n.endswith("mic.flac"):
                data = data[:-1] + b"x"
            dst.writestr(n, data)
    with pytest.raises(kit.ImportErrorKit, match="checksum"):
        kit.import_export(main, bad)

    # Path traversal / unexpected files.
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(z) as src, zipfile.ZipFile(evil, "w") as dst:
        for n in src.namelist():
            dst.writestr(n, src.read(n))
        dst.writestr("sessions/../../etc/x.json", b"{}")
    with pytest.raises(kit.ImportErrorKit, match="unexpected"):
        kit.import_export(main, evil)
    assert not main.session_dirs()


def test_id_collision_is_refused(tmp_path):
    friend = DataStore(tmp_path / "friend")
    v = _fake_visit(friend, "F-QQQQ")
    z = kit.export_visit(friend, v, tmp_path / "out")
    main = DataStore(tmp_path / "main")
    main.add_participant("left", owner=False, pid="F-QQQQ")
    p = main.participants()
    p["F-QQQQ"]["created"] = "1999-01-01T00:00:00"
    write_json(main.participants_path, p)
    with pytest.raises(kit.ImportErrorKit, match="collision"):
        kit.import_export(main, z)


def test_next_step_and_resume():
    v = {"block_order": ["a", "b", "c"], "steps": {}}
    assert kit.next_step(v) == "hwcheck"
    v["steps"]["hwcheck"] = {"status": "failed"}
    assert kit.next_step(v) == "hwcheck"
    for s in ["hwcheck", "practice", "block_1"]:
        v["steps"][s] = {"status": "complete"}
    v["steps"]["block_2"] = {"status": "aborted"}
    assert kit.next_step(v) == "block_3"


def test_bundle_contents(tmp_path):
    out = kit.make_bundle(tmp_path / "kit.zip")
    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
        top = kit.BUNDLE_TOP
        for need in ["run_session.command", "FRIENDS.md", "pyproject.toml", "uv.lock",
                     "echotouch/collect/wizard.py", "configs/collect.yaml"]:
            assert f"{top}/{need}" in names
        assert not any("data/" in n or "__pycache__" in n or n.startswith(f"{top}/tests") for n in names)
        mode = (z.getinfo(f"{top}/run_session.command").external_attr >> 16) & 0o777
        assert mode == 0o755


def test_export_scrubs_local_paths_and_names(tmp_path):
    friend = DataStore(tmp_path / "friend")
    v = _fake_visit(friend, "F-SCRB")
    sid = v["steps"]["block_1"]["session_id"]
    d = friend.sessions_dir / sid
    write_json(d / "tx.json", {"devices": {"input": {"name": "Alex's AirPods Pro"}}, "dir": str(friend.root / "x")})
    hw = friend.hwcheck_dir / "20260101-000000"
    hw.mkdir(parents=True)
    write_json(hw / "report.json", {"dir": str(hw)})
    v["steps"]["hwcheck"]["report_dir"] = "hwcheck/20260101-000000"
    kit.save_visit(friend, v)
    z = kit.export_visit(friend, v, tmp_path / "out")
    with zipfile.ZipFile(z) as zz:
        blob = b"".join(zz.read(n) for n in zz.namelist() if n.endswith((".json", ".jsonl"))).decode()
        assert f"hwcheck/{v['visit_id']}/report.json" in zz.namelist()
    assert str(tmp_path) not in blob and "Alex" not in blob and "<name>'s AirPods" in blob
    kit.import_export(DataStore(tmp_path / "main"), z)  # checksums still match after scrubbing
