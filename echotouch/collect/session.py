"""Data store, event log and live recording sessions.

Layout (PLAN.md §6.6):
  data/participants.json
  data/sessions/<session_id>/{mic.flac, tx.json, events.jsonl, meta.json, qc.json}

A session is one continuous recording: a gesture block, a practice block, or a
free-activity recording. Calibration (silence, a chirp per speaker, idle) is recorded at
the start of the same file and marked by events.
"""

from __future__ import annotations

import json
import os
import platform
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from echotouch import PROTOCOL_VERSION, __version__
from echotouch.audio.probe import TxRenderer, build_probe, make_chirp
from echotouch.audio.recorder import Recorder, device_info, resolve_device
from echotouch.config import ToneConfig
from echotouch.dsp.motion import MotionMonitor


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def read_events(path: Path) -> list[dict]:
    out = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # a torn last line after a crash
    except FileNotFoundError:
        pass
    return out


def slug(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "-", s.strip().lower()).strip("-")
    if not s:
        raise ValueError("empty name")
    return s


_ID_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no 0/O, 1/I/L


def random_participant_id(rng=None) -> str:
    """Anonymous ID like F-K7Q3 (31^4 ≈ 920k values), safe to create on any laptop."""
    import secrets

    pick = (lambda: rng.choice(_ID_ALPHABET)) if rng is not None else (lambda: secrets.choice(_ID_ALPHABET))
    return "F-" + "".join(pick() for _ in range(4))


class DataStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.sessions_dir = self.root / "sessions"
        self.participants_path = self.root / "participants.json"
        self.visits_dir = self.root / "visits"
        self.hwcheck_dir = self.root / "hwcheck"
        # The friends kit points this at a visible "Recordings to send" folder.
        out = os.environ.get("ECHOTOUCH_OUTBOX")
        self.outbox_dir = Path(out).expanduser() if out else self.root / "outbox"

    def ensure(self) -> None:
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    # ---- participants (pseudonymous: no names are stored) ---------------------------------
    def participants(self) -> dict:
        return read_json(self.participants_path, {}) or {}

    def add_participant(
        self, handedness: str, owner: bool, notes: str = "", pid: str | None = None, extra: dict | None = None
    ) -> str:
        """Register a participant. Default IDs are P01, P02, … (one data folder, one machine).
        Kit sessions pass a random `pid` (see `random_participant_id`) so IDs made on
        different laptops never collide when imported."""
        self.ensure()
        ps = self.participants()
        if owner and any(p.get("owner") for p in ps.values()):
            raise ValueError("an owner participant already exists")
        if pid is None:
            i = 1
            while f"P{i:02d}" in ps:
                i += 1
            pid = f"P{i:02d}"
        elif pid in ps:
            raise ValueError(f"participant {pid} already exists")
        ps[pid] = {
            "handedness": handedness,
            "owner": owner,
            "notes": notes,
            "created": datetime.now().isoformat(timespec="seconds"),
            **(extra or {}),
        }
        write_json(self.participants_path, ps)
        return pid

    def participant(self, pid: str) -> dict:
        ps = self.participants()
        pid = pid.upper()
        if pid not in ps:
            raise KeyError(f"unknown participant {pid}; add one with `participant add`")
        return ps[pid]

    # ---- sessions ------------------------------------------------------------------------
    def session_dirs(self) -> list[Path]:
        if not self.sessions_dir.exists():
            return []
        return sorted(d for d in self.sessions_dir.iterdir() if (d / "meta.json").exists())

    def sessions(self) -> list[dict]:
        out = []
        for d in self.session_dirs():
            m = read_json(d / "meta.json", {})
            m["_dir"] = d
            out.append(m)
        return out

    def new_session_dir(self, kind: str, participant: str, room: str, tag: str = "") -> Path:
        self.ensure()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = "_".join(x for x in [stamp, participant, room, kind, tag] if x)
        d = self.sessions_dir / name
        d.mkdir(parents=True, exist_ok=False)
        return d


class EventLog:
    """Append-only JSONL. Each line: {type, sample, wall, ...}. Flushed on every write."""

    def __init__(self, path: Path, clock):
        self.path = path
        self.clock = clock
        self._f = open(path, "a")
        self._lock = threading.Lock()
        self.events: list[dict] = []
        self.listeners: list = []

    def log(self, type_: str, sample: int | None = None, **fields) -> dict:
        ev = {"type": type_, "sample": int(self.clock() if sample is None else sample), "wall": round(time.time(), 3)}
        ev.update(fields)
        with self._lock:
            if self._f is not None:
                self._f.write(json.dumps(ev) + "\n")
                self._f.flush()
            self.events.append(ev)
        for fn in list(self.listeners):
            try:
                fn(ev)
            except Exception:
                pass
        return ev

    def close(self) -> None:
        with self._lock:
            if self._f is not None:
                self._f.close()
                self._f = None


class LiveSession:
    """One recording: device setup, probe, recorder, event log, live motion monitor, metadata."""

    def __init__(
        self,
        *,
        store: DataStore,
        kind: str,
        participant: str,
        room: str,
        tone_cfg: ToneConfig,
        collect_cfg: dict,
        meta_extra: dict | None = None,
        tag: str = "",
        in_device=None,
        out_device=None,
        in_channels: int | None = None,
        sim: bool = False,
        seed: int | None = None,
    ):
        self.store = store
        self.kind = kind
        self.participant = participant
        self.room = room
        self.tone_cfg = tone_cfg
        self.collect_cfg = collect_cfg
        self.meta_extra = meta_extra or {}
        self.tag = tag
        self.sim_mode = sim
        self.fs = tone_cfg.fs
        self.dir: Path | None = None
        self.started = False
        self.finished = False

        if sim:
            self.devices = {"input": {"name": "simulator"}, "output": {"name": "simulator"}}
            out_ch, in_ch = 2, in_channels or 1
            in_idx = out_idx = None
        else:
            import sounddevice as sd

            in_idx = resolve_device(in_device, "input")
            out_idx = resolve_device(out_device, "output")
            din, dout = device_info(in_idx), device_info(out_idx)
            self.devices = {"input": din, "output": dout}
            out_ch = 2 if dout["max_output_channels"] >= 2 else 1
            in_ch = in_channels or max(1, min(din["max_input_channels"], 4))
            sd.check_input_settings(device=in_idx, channels=in_ch, samplerate=self.fs, dtype="float32")
            sd.check_output_settings(device=out_idx, channels=out_ch, samplerate=self.fs, dtype="float32")
        self.in_channels, self.out_channels = in_ch, out_ch

        loop, self.tone_table = build_probe(tone_cfg, out_ch)
        self.renderer = TxRenderer(loop, self.fs, tone_cfg.fade_s)
        self.loop_len = len(loop)
        self.sim = None
        if sim:
            from echotouch.audio.sim import Simulator

            self.sim = Simulator(self.fs, self.tone_table, self.renderer, in_ch, seed=seed or 0)
        self._in_idx, self._out_idx = in_idx, out_idx
        self.recorder: Recorder | None = None
        self.log: EventLog | None = None
        self.monitor = MotionMonitor(self.fs, [t["freq"] for t in self.tone_table], collect_cfg["qc"])

    # ---- lifecycle -------------------------------------------------------------------------
    def start(self) -> None:
        self.dir = self.store.new_session_dir(self.kind, self.participant, self.room, self.tag)
        self.recorder = Recorder(
            fs=self.fs,
            blocksize=self.tone_cfg.blocksize,
            in_channels=self.in_channels,
            renderer=self.renderer,
            out_path=self.dir / "mic.flac",
            highpass_hz=self.tone_cfg.highpass_hz,
            subtype=self.tone_cfg.save_subtype,
            in_device=self._in_idx,
            out_device=self._out_idx,
            sim=self.sim,
        )
        self.log = EventLog(self.dir / "events.jsonl", self.recorder.sample_now)
        if self.sim is not None:
            self.log.listeners.append(self.sim.on_event)
        self.recorder.consumers.append(self.monitor.process)
        self.recorder.on_status = lambda msg, n: self.log.log(
            "clip" if msg == "input clip" else "xrun", sample=n, detail=msg
        )
        write_json(self.dir / "tx.json", self._tx_record())
        self.meta = self._initial_meta()
        write_json(self.dir / "meta.json", self.meta)
        self.recorder.start()
        self.started = True
        self.log.log("session_start", kind=self.kind)

    def calibrate(self, status: dict | None = None) -> None:
        """Silence → chirp per speaker → probe fade-in → settle → idle (noise floor)."""
        status = status if status is not None else {}
        cal = self.collect_cfg["calibration"]
        log, r = self.log, self.renderer
        try:
            status["text"] = "Measuring background noise. Keep hands away and stay quiet."
            log.log("calib_silence_start")
            time.sleep(cal["silence_s"])
            log.log("calib_silence_end")
            chirp = make_chirp(self.fs, cal["chirp_f0"], cal["chirp_f1"], cal["chirp_s"], cal["chirp_dbfs"])
            for ch in range(self.out_channels):
                name = "LR"[ch] if self.out_channels == 2 else "mono"
                status["text"] = f"Measuring speaker response ({name})."
                log.log("calib_chirp_start", channel=name)
                r.play_oneshot(chirp, ch)
                time.sleep(cal["chirp_s"])
                log.log("calib_chirp_end", channel=name)
                time.sleep(cal["gap_s"])
            status["text"] = "Starting the probe tones."
            log.log("probe_on")
            r.probe_on()
            time.sleep(self.tone_cfg.fade_s)
            s = self.recorder.sample_now()
            self.monitor.reset_static_at(s)
            log.log("static_reset", sample=s)
            time.sleep(cal["settle_s"])
            status["text"] = "Measuring the noise floor. Keep hands away and stay quiet."
            a = log.log("calib_idle_start")["sample"]
            time.sleep(cal["idle_s"])
            b = log.log("calib_idle_end")["sample"]
            self.monitor.set_floor_span(a, b)
            log.log("floor_span", start=a, end=b)
            t0 = time.monotonic()
            while not self.monitor.ready and time.monotonic() - t0 < 3:
                time.sleep(0.05)
            log.log("calib_done", floor_db=self.monitor.floor_db)
        except Exception as e:  # noqa: BLE001
            status["error"] = repr(e)
            raise
        finally:
            status["done"] = True

    def finish(self, status: str) -> dict:
        """Fade out, stop audio, finalise metadata. Idempotent."""
        if self.finished or not self.started:
            return self.meta if self.started else {}
        self.finished = True
        self.renderer.probe_off()
        time.sleep(self.tone_cfg.fade_s + 0.2)
        self.log.log("probe_off")
        self.log.log("session_end", status=status)
        self.recorder.stop()
        self.log.close()
        n = self.recorder.samples_written
        self.meta.update(
            {
                "status": status,
                "ended": datetime.now().isoformat(timespec="seconds"),
                "n_samples": n,
                "duration_s": round(n / self.fs, 2),
                "xruns": self.recorder.status_count,
                "clipped_blocks": self.recorder.clip_count,
                "input_peak": round(self.recorder.peak, 4),
                "floor_db": self.monitor.floor_db,
            }
        )
        if self.recorder.error is not None:
            self.meta["writer_error"] = repr(self.recorder.error)
        write_json(self.dir / "meta.json", self.meta)
        return self.meta

    # ---- records -----------------------------------------------------------------------------
    def _tx_record(self) -> dict:
        return {
            "fs": self.fs,
            "blocksize": self.tone_cfg.blocksize,
            "out_channels": self.out_channels,
            "in_channels": self.in_channels,
            "tones": self.tone_table,
            "loop_len": self.loop_len,
            "probe_peak_dbfs": self.tone_cfg.probe_peak_dbfs,
            "fade_s": self.tone_cfg.fade_s,
            "highpass_hz": self.tone_cfg.highpass_hz,
            "save_subtype": self.tone_cfg.save_subtype,
            "phase_convention": "output sample n carries cos(2*pi*freq*n/fs + phase) * amplitude",
            "devices": self.devices,
        }

    def _initial_meta(self) -> dict:
        ps = self.store.participants().get(self.participant, {})
        m = {
            "session_id": self.dir.name,
            "kind": self.kind,
            "participant": self.participant,
            "owner": bool(ps.get("owner")),
            "handedness": ps.get("handedness"),
            "room": self.room,
            "status": "recording",
            "started": datetime.now().isoformat(timespec="seconds"),
            "fs": self.fs,
            "in_channels": self.in_channels,
            "sim": self.sim_mode,
            "protocol_version": PROTOCOL_VERSION,
            "software": {
                "echotouch": __version__,
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "numpy": np.__version__,
            },
        }
        m.update(self.meta_extra)
        return m
