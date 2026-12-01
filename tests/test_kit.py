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


def test_paced_round_is_balanced_and_alternates():
    from echotouch.collect.paced import round_minutes, round_sets, set_trials

    cfg, g = load_collect(), load_gestures()
    sc = cfg["session"]
    rng = np.random.default_rng(3)
    sets = round_sets(sc, rng)
    assert sorted(st["id"] for st in sets) == sorted(st["id"] for st in sc["sets"])
    assert not any("none" in a and "none" in b for a, b in zip(sets, sets[1:]))
    trials = [t for i, st in enumerate(sets) for t in set_trials(st, g, rng, f"r1s{i:02d}a1")]
    c = Counter(t["label"] for t in trials if t["kind"] == "gesture")
    assert set(c) == set(sc["gestures"]) and len(set(c.values())) == 1  # all six equally often
    assert len({t["trial_id"] for t in trials}) == len(trials)
    pp = set_trials(next(st for st in sc["sets"] if st["id"] == "push_pull"), g, rng, "x")
    assert [t["label"] for t in pp[:4]] == ["push", "pull", "push", "pull"]
    for st in sc["sets"]:
        lo, hi = st["interval_s"]
        assert all(lo <= t["interval_s"] <= hi for t in set_trials(st, g, rng, "y"))
    total = 3 * round_minutes(sc) + 6  # 3 rounds + setup, sound check, free use
    assert total <= 30, total


def test_beep_stays_out_of_the_probe_band():
    from echotouch.audio.probe import make_beep

    fs = 48000
    b = make_beep(fs, 1000, 60, -26)
    spec = np.abs(np.fft.rfft(b, 1 << 16))
    f = np.fft.rfftfreq(1 << 16, 1 / fs)
    peak = spec.max()
    assert 20 * np.log10(spec[f > 15000].max() / peak) < -100


def test_renderer_records_exact_beep_start():
    from echotouch.audio.probe import TxRenderer, make_beep

    r = TxRenderer(np.zeros((96, 2), dtype=np.float32), 48000, 0.1)
    r.render(480)
    r.play_oneshot(make_beep(48000), None, tag="t1")
    out = r.render(480)
    assert r.oneshot_starts["t1"] == 480 and np.abs(out[:, 0]).max() > 0 and np.abs(out[:, 1]).max() > 0


def test_export_import_roundtrip(tmp_path):
    friend = DataStore(tmp_path / "friend")
    v = _fake_visit(friend, "F-ABCD")
    z = kit.export_visit(friend, v, tmp_path / "out")
    main = DataStore(tmp_path / "main")
    main.add_participant("right", owner=True)
    r = kit.import_export(main, z)
    assert r["participant_added"] and len(r["added"]) == 5 and not r["skipped"]
    assert "F-ABCD" in main.participants() and "P01" in main.participants()
    assert len(main.session_dirs()) == 5
    assert (main.visits_dir / f"{v['visit_id']}.json").exists()
    meta = json.loads((main.session_dirs()[0] / "meta.json").read_text())
    assert meta["imported"]["from"] == z.name
    # Importing the same file again changes nothing.
    r2 = kit.import_export(main, z)
    assert not r2["added"] and len(r2["skipped"]) == 5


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
    for s in ["hwcheck", "block_1"]:
        v["steps"][s] = {"status": "complete"}
    v["steps"]["block_2"] = {"status": "aborted"}
    assert kit.next_step(v) == "block_3"


def test_stage_app_copies_code_only(tmp_path):
    from echotouch.collect.kitbuild import stage_app

    stage_app(tmp_path / "app")
    names = {str(p.relative_to(tmp_path / "app")) for p in (tmp_path / "app").rglob("*") if p.is_file()}
    assert "echotouch/collect/wizard.py" in names and "configs/collect.yaml" in names
    assert not any("__pycache__" in n or n.startswith(("tests", "data")) for n in names)


def test_kit_files_exist():
    from echotouch.config import ROOT

    launcher = ROOT / "kit" / "Start EchoTouch.command"
    assert launcher.exists() and launcher.stat().st_mode & 0o111
    assert (ROOT / "kit" / "READ ME FIRST.html").exists()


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


def test_session_tags():
    used = {"harry-1"}
    assert kit.normalize_tag("Harry", used) == ("harry-2", "")
    assert kit.normalize_tag("  Mei Ling 1 ", used) == ("mei-ling-1", "")
    assert kit.normalize_tag("harry-3", used) == ("harry-3", "")
    tag, err = kit.normalize_tag("harry-1", used)
    assert tag is None and "harry-2" in err
    assert kit.normalize_tag("!!!", used)[0] is None
    assert kit.tag_name("mei-ling-1") == "mei-ling" and kit.tag_name("harry") == "harry"


def test_export_name_uses_tag(tmp_path):
    friend = DataStore(tmp_path / "friend")
    v = _fake_visit(friend, "F-TAGS")
    v["session_tag"] = "harry-2"
    z = kit.export_visit(friend, v, tmp_path / "out")
    assert z.name.startswith("echotouch_harry-2_F-TAGS_")
    r = kit.import_export(DataStore(tmp_path / "main"), z)
    assert r["session_tag"] == "harry-2"


def test_visit_ids_never_collide(tmp_path):
    store = DataStore(tmp_path / "d")
    a = kit.new_visit(store, "F-AAAA", "r", ["x"], {"session_tag": "harry-1"})
    b = kit.new_visit(store, "F-AAAA", "r", ["x"], {"session_tag": "harry-1"})
    assert a["visit_id"] != b["visit_id"] and len(kit.visits(store)) == 2
