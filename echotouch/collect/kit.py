"""Session kit: visit state, export to one zip, and import into the main dataset.
(The self-contained kit you send to friends is built by kitbuild.py.)

A *visit* is one person's self-guided session (`session` command): hardware check,
three paced rounds and a short free recording, all in one room on one laptop. Each
recording is an ordinary session directory; the visit file just ties them together:

  data/visits/<visit_id>.json

Export zip layout (all paths are validated on import):
  manifest.json                         format, ids, sha256 + size of every file
  participants/<pid>.json               the participant record (no names)
  visits/<visit_id>.json
  hwcheck/<visit_id>/report.json        hardware-check numbers (raw check audio is NOT exported)
  sessions/<session_id>/{mic.flac, events.jsonl, meta.json, tx.json, qc.json}
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

from echotouch import PROTOCOL_VERSION, __version__
from echotouch.collect.session import DataStore, read_json, write_json

EXPORT_FORMAT = "echotouch-session-export"
SESSION_FILES = ("mic.flac", "events.jsonl", "meta.json", "tx.json", "qc.json")
_NAME = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
ALLOWED = re.compile(
    rf"^(manifest\.json"
    rf"|participants/{_NAME}\.json"
    rf"|visits/{_NAME}\.json"
    rf"|hwcheck/{_NAME}/report\.json"
    rf"|sessions/{_NAME}/(?:{'|'.join(re.escape(f) for f in SESSION_FILES)}))$"
)


# ---- visits ----------------------------------------------------------------------------------
def visit_steps(n_blocks: int) -> list[str]:
    return ["hwcheck", *[f"block_{i + 1}" for i in range(n_blocks)], "free"]


def new_visit(store: DataStore, participant: str, room: str, block_order: list[str], extra: dict) -> dict:
    store.visits_dir.mkdir(parents=True, exist_ok=True)
    base = "_".join(x for x in [datetime.now().strftime("%Y%m%d-%H%M%S"), participant, extra.get("session_tag")] if x)
    vid, k = base, 2
    while (store.visits_dir / f"{vid}.json").exists():  # never overwrite another visit
        vid, k = f"{base}-{k}", k + 1
    v = {
        "visit_id": vid,
        "participant": participant,
        "room": room,
        "block_order": block_order,
        "steps": {},
        "status": "in_progress",
        "created": datetime.now().isoformat(timespec="seconds"),
        "protocol_version": PROTOCOL_VERSION,
        "software": __version__,
        **extra,
    }
    save_visit(store, v)
    return v


def save_visit(store: DataStore, v: dict) -> None:
    store.visits_dir.mkdir(parents=True, exist_ok=True)
    v["updated"] = datetime.now().isoformat(timespec="seconds")
    write_json(store.visits_dir / f"{v['visit_id']}.json", v)


def visits(store: DataStore) -> list[dict]:
    if not store.visits_dir.exists():
        return []
    out = [read_json(p, {}) for p in sorted(store.visits_dir.glob("*.json"))]
    return [v for v in out if v.get("visit_id")]


def unfinished_visit(store: DataStore, include_sim: bool = False) -> dict | None:
    vs = [v for v in visits(store) if v.get("status") == "in_progress" and (include_sim or not v.get("sim"))]
    return vs[-1] if vs else None


def next_step(v: dict) -> str | None:
    for s in visit_steps(len(v["block_order"])):
        if v["steps"].get(s, {}).get("status") not in ("complete", "aborted", "skipped"):
            return s
    return None


# ---- session tags (e.g. harry-1, harry-2) -------------------------------------------------------
_TAG_NUM = re.compile(r"(.+?)-(\d+)")


def tag_name(tag: str) -> str:
    """'harry-2' -> 'harry' (the person part of a session tag)."""
    m = _TAG_NUM.fullmatch(tag)
    return m.group(1) if m else tag


def used_tags(store: DataStore) -> set[str]:
    return {v["session_tag"] for v in visits(store) if v.get("session_tag")}


def normalize_tag(text: str, used: set[str]) -> tuple[str | None, str]:
    """Clean a typed tag. Returns (tag, "") or (None, message for the person).

    Lowercase letters, digits and dashes only. A bare name gets the next free number
    ("harry" -> "harry-1", or "harry-2" if harry-1 exists on this laptop)."""
    t = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    if not t:
        return None, "Type a name and a number, like harry-1."
    if len(t) > 32:
        return None, "That's a bit long. Keep it under 32 characters."
    if not _TAG_NUM.fullmatch(t):
        n = 1
        while f"{t}-{n}" in used:
            n += 1
        t = f"{t}-{n}"
    if t in used:
        name, n = tag_name(t), 1
        while f"{name}-{n}" in used:
            n += 1
        return None, f"'{t}' was already used on this laptop. Try {name}-{n}."
    return t, ""


# ---- export ----------------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_visit(store: DataStore, v: dict, out_dir: Path | None = None) -> Path:
    """Write one zip with everything a visit recorded. Returns its path."""
    pid = v["participant"]
    out_dir = Path(out_dir or store.outbox_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    tag = v.get("session_tag")
    out = out_dir / (f"echotouch_{tag}_{pid}_{stamp}.zip" if tag else f"echotouch_{pid}_{stamp}.zip")

    members: dict[str, Path | bytes] = {}
    p = store.participants().get(pid)
    if p is None:
        raise KeyError(f"participant {pid} not found")
    members[f"participants/{pid}.json"] = json.dumps({"participant": pid, **p}, indent=2).encode()
    members[f"visits/{v['visit_id']}.json"] = json.dumps(v, indent=2, default=str).encode()
    hw = v.get("steps", {}).get("hwcheck", {}).get("report_dir")
    if hw:
        hwp = Path(hw) if Path(hw).is_absolute() else store.root / hw
        if (hwp / "report.json").exists():
            members[f"hwcheck/{v['visit_id']}/report.json"] = hwp / "report.json"
    for sid in session_ids(v):
        d = store.sessions_dir / sid
        for name in SESSION_FILES:
            if (d / name).exists():
                members[f"sessions/{sid}/{name}"] = d / name

    # Scrub local paths and personal device names from every JSON file before it leaves the laptop.
    for name, src in list(members.items()):
        if name.endswith((".json", ".jsonl")):
            raw = src if isinstance(src, bytes) else src.read_bytes()
            members[name] = scrub(raw.decode("utf-8"), store.root).encode("utf-8")

    files = {}
    for name, src in members.items():
        if isinstance(src, bytes):
            files[name] = {"sha256": hashlib.sha256(src).hexdigest(), "size": len(src)}
        else:
            files[name] = {"sha256": _sha256(src), "size": src.stat().st_size}
    manifest = {
        "format": EXPORT_FORMAT,
        "format_version": 1,
        "created": datetime.now().isoformat(timespec="seconds"),
        "participant": pid,
        "visit_id": v["visit_id"],
        "visit_status": v.get("status"),
        "session_tag": v.get("session_tag"),
        "sessions": session_ids(v),
        "software": __version__,
        "protocol_version": PROTOCOL_VERSION,
        "files": files,
    }
    tmp = out.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=2), compress_type=zipfile.ZIP_DEFLATED)
        for name, src in members.items():
            ct = zipfile.ZIP_STORED if name.endswith(".flac") else zipfile.ZIP_DEFLATED  # FLAC is already compressed
            if isinstance(src, bytes):
                z.writestr(name, src, compress_type=ct)
            else:
                z.write(src, name, compress_type=ct)
    tmp.replace(out)
    return out


_POSSESSIVE = re.compile(r"[^\s\"'’]+['’]s(?= )")


def scrub(text: str, data_root: Path) -> str:
    """Remove the data folder's absolute path, the home folder and "Name's <device>" from text."""
    root = str(Path(data_root).resolve())
    for p in sorted({root, str(Path(data_root)), str(Path.home())}, key=len, reverse=True):
        if p and p != "/":
            text = text.replace(p, "<data>" if p in (root, str(Path(data_root))) else "~")
    return _POSSESSIVE.sub("<name>'s", text)


def session_ids(v: dict) -> list[str]:
    """Every recording the visit made, including blocks that were ended early and redone."""
    out = []
    for st in v.get("steps", {}).values():
        for sid in st.get("all_sessions", []) or ([st["session_id"]] if st.get("session_id") else []):
            if sid not in out:
                out.append(sid)
    return out


# ---- import ----------------------------------------------------------------------------------
class ImportErrorKit(Exception):
    pass


def import_export(store: DataStore, zip_path: Path, dry_run: bool = False) -> dict:
    """Merge one export zip into `store`. Verifies every file; skips sessions already present."""
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        bad = [n for n in names if not ALLOWED.match(n) or ".." in n.split("/")]
        if bad:
            raise ImportErrorKit(f"unexpected paths in zip (refusing to import): {bad[:5]}")
        try:
            manifest = json.loads(z.read("manifest.json"))
        except KeyError:
            raise ImportErrorKit("no manifest.json: not an EchoTouch session export") from None
        if manifest.get("format") != EXPORT_FORMAT:
            raise ImportErrorKit(f"unknown format {manifest.get('format')!r}")
        files = manifest.get("files", {})
        missing = [n for n in files if n not in names]
        extra = [n for n in names if n != "manifest.json" and n not in files]
        if missing or extra:
            raise ImportErrorKit(f"zip does not match its manifest (missing {missing[:3]}, extra {extra[:3]})")
        for n, info in files.items():
            h = hashlib.sha256()
            with z.open(n) as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != info["sha256"]:
                raise ImportErrorKit(f"checksum mismatch for {n}: the file is corrupted, ask for it again")

        pid = manifest["participant"]
        vid = manifest["visit_id"]
        report = {"participant": pid, "visit_id": vid, "added": [], "skipped": [], "participant_added": False,
                  "session_tag": manifest.get("session_tag")}
        prec = json.loads(z.read(f"participants/{pid}.json"))
        prec.pop("participant", None)
        ps = store.participants()
        if pid in ps:
            if ps[pid].get("created") != prec.get("created"):
                raise ImportErrorKit(
                    f"participant ID {pid} already exists in your data with a different record "
                    "(an ID collision); rename one before importing"
                )
        else:
            report["participant_added"] = True

        by_session: dict[str, list[str]] = {}
        for n in files:
            if n.startswith("sessions/"):
                by_session.setdefault(n.split("/")[1], []).append(n)
        for sid, members in sorted(by_session.items()):
            dest = store.sessions_dir / sid
            if (dest / "meta.json").exists():
                report["skipped"].append(sid)
                continue
            report["added"].append(sid)
            if dry_run:
                continue
            tmp = store.sessions_dir / f".importing-{sid}"
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir(parents=True)
            for n in members:
                with z.open(n) as src, open(tmp / n.split("/")[-1], "wb") as dst:
                    shutil.copyfileobj(src, dst)
            meta = read_json(tmp / "meta.json", {})
            meta["imported"] = {"from": zip_path.name, "at": datetime.now().isoformat(timespec="seconds")}
            write_json(tmp / "meta.json", meta)
            tmp.rename(dest)

        if not dry_run:
            store.ensure()
            if report["participant_added"]:
                ps = store.participants()
                ps[pid] = {**prec, "imported_from": zip_path.name}
                write_json(store.participants_path, ps)
            store.visits_dir.mkdir(parents=True, exist_ok=True)
            write_json(store.visits_dir / f"{vid}.json", json.loads(z.read(f"visits/{vid}.json")))
            hw = f"hwcheck/{vid}/report.json"
            if hw in files:
                d = store.hwcheck_dir / vid
                d.mkdir(parents=True, exist_ok=True)
                (d / "report.json").write_bytes(z.read(hw))
    return report
