"""Trial windows → velocity-axis Doppler images (PLAN.md §5.3, §7).

For every usable trial in data/index.csv (plus negatives cut from the free-use recordings):

  1. Demodulate each probe tone to a 1 kHz complex baseband (chunked; same demodulator as live QC).
  2. Find the motion onset with the offline detector; the window starts 0.3 s before it
     (fallback when nothing was detected: cue + 0.45 s, the typical reaction time).
  3. Remove the static echo (1 s moving mean), take a short-time spectrum (128 ms, 10 ms hop),
     map each tone's Doppler axis onto one hand-velocity axis, average the tones of each speaker,
     and express power in dB relative to that tone group's static echo.

Output per window: float16 [2 speakers, 64 velocity bins, 160 frames] (−2…+2 m/s, 1.6 s).
Everything is cached in data/derived/ and fully regenerable from data/sessions/.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import stft

from echotouch.collect.qc import detect_offline
from echotouch.collect.session import read_events, read_json
from echotouch.dsp.motion import mix_decimate

C_SOUND = 343.0
CLASSES = ["tap", "double_tap", "push", "pull", "swipe_left", "swipe_right", "none"]


@dataclass(frozen=True)
class WindowSpec:
    fs_bb: int = 1000          # baseband rate (Hz)
    win_s: float = 1.6         # window length
    pre_s: float = 0.3         # window starts this long before the detected onset
    fallback_onset_s: float = 0.45
    nperseg: int = 128         # STFT length (128 ms)
    hop: int = 10              # 10 ms
    nfft: int = 256
    v_max: float = 2.0         # m/s
    n_v: int = 64
    static_s: float = 1.0      # static-echo estimate length
    # "centered": 1 s moving mean around each sample (needs 0.5 s of future audio; offline only).
    # "pre": mean of the static_s *before* the window, frozen over it (causal: usable live).
    static_mode: str = "centered"

    @property
    def n_t(self) -> int:
        return int(round(self.win_s * self.fs_bb / self.hop))

    @property
    def velocity(self) -> np.ndarray:
        return np.linspace(-self.v_max, self.v_max, self.n_v)


def baseband(path: Path, fs: int, tones: list[int], chunk_s: float = 20.0) -> np.ndarray:
    """Complex baseband at 1 kHz for each tone over the whole file: [K, M]. Chunked to bound memory."""
    dec = fs // 1000
    tones_a = np.asarray(tones, dtype=np.int64)
    out, prev = [], None
    n0 = 0
    block = int(chunk_s * fs) // dec * dec
    with sf.SoundFile(str(path)) as f:
        while True:
            x = f.read(block, dtype="float64", always_2d=True)
            if len(x) == 0:
                break
            x = x[: len(x) // dec * dec, 0]
            if len(x) == 0:
                break
            z, prev = mix_decimate(x, n0, fs, tones_a, prev)
            out.append(z.astype(np.complex64))
            n0 += len(x)
    z = np.concatenate(out, axis=1)
    z[:, 0] = z[:, 1]  # first sample has no previous block (see MotionEnergy)
    return z


class DopplerImager:
    """Baseband → Doppler image. Shared by the dataset builder and the live runtime."""

    def __init__(self, tones: list[int], channels: list[int], spec: WindowSpec):
        self.spec, self.tones, self.channels = spec, list(tones), list(channels)
        f = np.fft.fftshift(np.fft.fftfreq(spec.nfft, 1 / spec.fs_bb))
        chans = sorted(set(self.channels))
        self.group = [chans.index(c) if len(chans) == 2 else 0 for c in self.channels]  # 0 = left, 1 = right
        self.mono = len(chans) < 2
        # Linear-interpolation matrix per tone: Doppler bins → common velocity grid.
        self.W = np.stack([_interp_matrix(f * C_SOUND / (2 * tone), spec.velocity) for tone in self.tones])
        self.pad = spec.nperseg // 2
        self.span = spec.n_t * spec.hop + 2 * self.pad      # baseband samples a window needs
        self.static_n = int(spec.static_s * spec.fs_bb)

    def from_dynamic(self, dyn: np.ndarray, static_pow: np.ndarray) -> np.ndarray | None:
        """dyn: [K, span] static-free baseband. Returns [2, n_v, n_t] float32, dB re static echo."""
        sp = self.spec
        _, _, Z = stft(dyn, fs=sp.fs_bb, window="hann", nperseg=sp.nperseg, noverlap=sp.nperseg - sp.hop,
                       nfft=sp.nfft, return_onesided=False, boundary=None, padded=False, axis=-1)
        P = np.abs(np.fft.fftshift(Z, axes=1)) ** 2
        if P.shape[2] < sp.n_t:
            return None
        P = P[:, :, : sp.n_t] / (static_pow[:, None, None] + 1e-20)
        V = np.einsum("kvf,kft->kvt", self.W, P)
        img = np.zeros((2, sp.n_v, sp.n_t))
        for g in (0, 1):
            sel = [i for i, gg in enumerate(self.group) if gg == g] or list(range(len(self.tones)))
            img[g] = V[sel].mean(axis=0)
        if self.mono:
            img[1] = img[0]
        return (10 * np.log10(img + 1e-12)).astype(np.float32)

    def from_raw_pre(self, z: np.ndarray) -> np.ndarray | None:
        """Causal ("pre") image. z: raw baseband [K, static_n + span]: the static_s before the window, then the window."""
        if z.shape[1] < self.static_n + self.span:
            return None
        static = z[:, : self.static_n].mean(axis=1)
        dyn = z[:, self.static_n : self.static_n + self.span] - static[:, None]
        return self.from_dynamic(dyn, np.abs(static) ** 2)


class SessionImager:
    """Holds one session's baseband and turns any window start into a Doppler image."""

    def __init__(self, session_dir: Path, spec: WindowSpec):
        self.dir, self.spec = session_dir, spec
        tx = read_json(session_dir / "tx.json")
        self.fs = int(tx["fs"])
        self.tones = [int(t["freq"]) for t in tx["tones"]]
        self.channels = [int(t["channel"]) for t in tx["tones"]]
        self.imager = DopplerImager(self.tones, self.channels, spec)
        z = baseband(session_dir / "mic.flac", self.fs, self.tones)
        self.n = z.shape[1]
        if spec.static_mode == "pre":
            self.z = z
        else:
            k = int(spec.static_s * spec.fs_bb)
            static = uniform_filter1d(z.real, k, axis=1) + 1j * uniform_filter1d(z.imag, k, axis=1)
            self.dyn = (z - static).astype(np.complex64)
            # Static echo level per tone: median over the recording once the probe is on.
            mag = np.abs(static)
            on = mag.mean(axis=0) > 0.1 * np.median(mag.mean(axis=0))
            self.static_pow = np.median(mag[:, on] ** 2, axis=1) + 1e-20

    def image(self, start_bb: int) -> np.ndarray | None:
        """Doppler image for a window starting at baseband sample start_bb: [2, n_v, n_t] float32 (dB re static)."""
        im = self.imager
        a, b = start_bb - im.pad, start_bb - im.pad + im.span
        if self.spec.static_mode == "pre":
            if a - im.static_n < 0 or b > self.n:
                return None
            return im.from_raw_pre(self.z[:, a - im.static_n : b])
        if a < 0 or b > self.n:
            return None
        return im.from_dynamic(self.dyn[:, a:b], self.static_pow)


def _interp_matrix(x_src: np.ndarray, x_dst: np.ndarray) -> np.ndarray:
    """Matrix M with M @ y == np.interp(x_dst, x_src, y) (x_src increasing)."""
    M = np.zeros((len(x_dst), len(x_src)))
    j = np.clip(np.searchsorted(x_src, x_dst) - 1, 0, len(x_src) - 2)
    w = (x_dst - x_src[j]) / (x_src[j + 1] - x_src[j])
    w = np.clip(w, 0, 1)
    M[np.arange(len(x_dst)), j] = 1 - w
    M[np.arange(len(x_dst)), j + 1] = w
    return M


def _onset(events_det: list, cue: int, window: int, fs: int, spec: WindowSpec) -> tuple[int, str]:
    lo = cue - int(0.2 * fs)
    starts = [s for (s, e, _) in events_det if lo <= s < cue + window]
    if starts:
        return min(starts), "detector"
    return cue + int(spec.fallback_onset_s * fs), "fallback"


CACHE_VERSION = 1  # bump when the windowing code changes, to force a rebuild


def _session_key(d: Path, what: str, trial_ids: list[str], spec: WindowSpec, collect_cfg: dict,
                 free_windows_per_min: float, seed: int) -> str:
    import hashlib

    fp = {f: [(d / f).stat().st_size, int((d / f).stat().st_mtime)] for f in ("mic.flac", "events.jsonl")}
    blob = json.dumps([CACHE_VERSION, asdict(spec), what, trial_ids, fp, collect_cfg["qc"], free_windows_per_min, seed],
                      sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def session_windows(d: Path, meta: dict, what: str, trials: pd.DataFrame, spec: WindowSpec, collect_cfg: dict,
                    free_windows_per_min: float, seed: int) -> tuple[list[np.ndarray], list[dict]]:
    """All windows of one session (prompted trials, or negatives from a free-use recording)."""
    sid = d.name
    im = SessionImager(d, spec)
    fs = im.fs
    dec_per_bb = fs // spec.fs_bb
    det, _ = detect_offline(d, collect_cfg["qc"])
    base = {
        "session_id": sid, "participant": meta.get("participant"), "session_tag": meta.get("session_tag"),
        "visit_id": meta.get("visit_id"), "condition": meta.get("condition"), "distance": meta.get("distance"),
        "design": meta.get("design", "interleaved"), "placement": meta.get("placement"),
        "mac_model": (meta.get("machine") or {}).get("mac_model"),
    }
    X, rows = [], []
    if what == "trials":
        timing = meta.get("timing", collect_cfg["timing"])
        default_w = timing["perform_s"] + collect_cfg["qc"]["window_pad_s"]
        for _, t in trials.iterrows():
            cue = int(t["cue_sample"])
            w = float(t["window_s"]) if pd.notna(t.get("window_s")) and t.get("window_s") else default_w
            onset, how = _onset(det, cue, int(w * fs), fs, spec)
            start = (onset - int(spec.pre_s * fs)) // dec_per_bb
            img = im.image(start)
            if img is None:
                continue
            X.append(img.astype(np.float16))
            rows.append({**base, "source": "trial", "trial_id": t["trial_id"],
                         "label": t["label"] if t["kind"] == "gesture" else "none",
                         "kind": t["kind"], "prompt": t["prompt"], "set_id": t.get("set_id"), "rep": t.get("rep"),
                         "onset_after_cue_s": round((onset - cue) / fs, 3), "aligned_by": how,
                         "start_sample": start * dec_per_bb})
    else:
        # Negatives from normal laptop use: detected motion events (hard negatives) plus random
        # windows, capped at free_windows_per_min. Seeded per session, so caches are stable.
        rng = np.random.default_rng([seed, int.from_bytes(sid.encode()[-8:], "little")])
        probe_on = next((e["sample"] for e in read_events(d / "events.jsonl") if e["type"] == "free_start"), 0)
        dur_min = (im.n * dec_per_bb - probe_on) / fs / 60
        cap = max(1, int(free_windows_per_min * dur_min))
        starts = [s - int(spec.pre_s * fs) for (s, e, _) in det if s > probe_on]
        starts = list(rng.permutation(starts))[: cap // 2] if starts else []
        n_det = len(starts)
        hi = im.n * dec_per_bb - int((spec.win_s + 0.2) * fs)
        if hi > probe_on:
            starts += list(rng.integers(probe_on, hi, cap - n_det))
        for j, st in enumerate(starts):
            img = im.image(int(st) // dec_per_bb)
            if img is None:
                continue
            X.append(img.astype(np.float16))
            rows.append({**base, "source": "free", "trial_id": f"free{j:03d}", "label": "none", "kind": "free",
                         "prompt": "free", "set_id": None, "rep": None, "onset_after_cue_s": None,
                         "aligned_by": "detector" if j < n_det else "random", "start_sample": int(st)})
    return X, rows


def build(data_root: Path, collect_cfg: dict, spec: WindowSpec = WindowSpec(), out: Path | None = None,
          free_windows_per_min: float = 6.0, rng_seed: int = 0, progress=print) -> Path:
    """Build the window cache: X.npy (float16), meta.csv, spec.json.

    Incremental: each session's windows are cached in <out>/by_session/ under a key of the
    session's files, its usable trial list and all settings, so only new or changed sessions
    are recomputed."""
    out = Path(out or data_root / "derived" / "windows_v1")
    per = out / "by_session"
    per.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(data_root / "index.csv")
    idx = idx[idx["usable"].astype(str) == "True"].copy()
    sessions_dir = data_root / "sessions"
    meta_by_sid = {d.name: read_json(d / "meta.json", {}) for d in sessions_dir.iterdir() if (d / "meta.json").exists()}
    trial_sessions = sorted(idx["session_id"].unique())
    free_sessions = sorted(s for s, m in meta_by_sid.items()
                           if m.get("kind") == "free" and m.get("status") in ("complete", "aborted") and not m.get("sim"))
    jobs = [(s, "trials") for s in trial_sessions] + [(s, "free") for s in free_sessions]

    X, rows, used, n_new = [], [], set(), 0
    for i, (sid, what) in enumerate(jobs):
        d = sessions_dir / sid
        trials = idx[idx["session_id"] == sid]
        key = _session_key(d, what, list(trials["trial_id"]), spec, collect_cfg, free_windows_per_min, rng_seed)
        f_npz, f_csv = per / f"{sid}.{key}.npz", per / f"{sid}.{key}.csv"
        used |= {f_npz.name, f_csv.name}
        if f_npz.exists() and f_csv.exists():
            xs = list(np.load(f_npz)["X"])
            rs = pd.read_csv(f_csv).to_dict("records") if f_csv.stat().st_size > 1 else []
        else:
            progress(f"[{i + 1}/{len(jobs)}] {sid} ({what})")
            xs, rs = session_windows(d, meta_by_sid.get(sid, {}), what, trials, spec, collect_cfg,
                                     free_windows_per_min, rng_seed)
            np.savez(f_npz, X=np.stack(xs) if xs else np.zeros((0, 2, spec.n_v, spec.n_t), np.float16))
            pd.DataFrame(rs).to_csv(f_csv, index=False)
            n_new += 1
        X += xs
        rows += rs
    for f in per.iterdir():  # drop caches of sessions or settings that no longer apply
        if f.name not in used:
            f.unlink()

    X = np.stack(X)
    meta = pd.DataFrame(rows)
    np.save(out / "X.npy", X)
    meta.to_csv(out / "meta.csv", index=False)
    (out / "spec.json").write_text(json.dumps({**asdict(spec), "classes": CLASSES, "shape": list(X.shape[1:])}, indent=2))
    progress(f"{n_new} session(s) computed, {len(jobs) - n_new} reused · {len(meta)} windows {X.shape} → {out}")
    return out


def load(cache: Path) -> tuple[np.ndarray, pd.DataFrame, dict]:
    cache = Path(cache)
    return np.load(cache / "X.npy"), pd.read_csv(cache / "meta.csv"), json.loads((cache / "spec.json").read_text())
