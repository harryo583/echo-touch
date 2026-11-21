"""Motion energy and a SoundWave-style event detector (PLAN.md §5, §7).

Used during collection for live QC, and offline to re-run QC on saved sessions.
Every threshold is relative: motion power is measured relative to each tone's own
static (direct-path) level, and the detector thresholds are relative to the room's
noise floor measured during calibration. So it is insensitive to speaker volume,
device gain and per-tone frequency response.

All sample indices are absolute positions in the recording (sample 0 = first input
sample), so streaming and offline processing give identical results.
"""

from __future__ import annotations

import threading

import numpy as np
from scipy.signal import lfilter


def mix_decimate(x: np.ndarray, n0: int, fs: int, tones: np.ndarray, prev_block: np.ndarray | None):
    """Mix each tone to DC and decimate to 1 kHz with a 2 ms boxcar.

    The boxcar spans 2*dec samples (96 at 48 kHz). Its nulls at every multiple of 500 Hz
    reject the other tones' static echoes. It is evaluated every dec samples as the mean
    of two consecutive dec-sample block sums.

    x must start at absolute sample n0 (a multiple of dec), with len(x) a multiple of dec.
    Returns (z [K, M] complex baseband at 1 kHz, last block sum for the next call).
    """
    dec = fs // 1000
    n = n0 + np.arange(len(x), dtype=np.int64)
    ph = (2 * np.pi / fs) * ((tones[:, None] * n[None, :]) % fs)
    mixed = x[None, :] * np.exp(-1j * ph)
    s = mixed.reshape(len(tones), -1, dec).sum(axis=-1)
    prev = s[:, :1] if prev_block is None else prev_block[:, None]
    z = (s + np.concatenate([prev, s[:, :-1]], axis=1)) / (2 * dec)
    return z, s[:, -1].copy()


def demod_baseband(x: np.ndarray, fs: int, tones, n0: int = 0) -> np.ndarray:
    """One-shot complex baseband (1 kHz) for each tone, for offline analysis."""
    dec = fs // 1000
    start = (-n0) % dec
    x = np.asarray(x, dtype=np.float64)[start:]
    x = x[: len(x) // dec * dec]
    z, _ = mix_decimate(x, n0 + start, fs, np.asarray(tones, dtype=np.int64), None)
    return z


class MotionEnergy:
    """Streaming per-frame motion energy in dB, relative to each tone's static level."""

    def __init__(self, fs: int, tones, frame_s: float = 0.01, static_tau_s: float = 1.0):
        if fs % 1000:
            raise ValueError("fs must be a multiple of 1000")
        self.fs = fs
        self.dec = fs // 1000
        self.frame_dec = max(1, int(round(frame_s * 1000)))
        self.frame_len = self.frame_dec * self.dec
        self.tones = np.asarray(sorted(tones), dtype=np.int64)
        self.alpha = 1.0 / (static_tau_s * 1000.0)
        self._pending = np.zeros(0)
        self._pending_n0 = 0
        self._next_n: int | None = None
        self._prev_block: np.ndarray | None = None
        self._zi: np.ndarray | None = None
        self._prev_z: np.ndarray | None = None
        self._resets: list[int] = []
        self._lock = threading.Lock()

    def reset_static_at(self, sample: int) -> None:
        """Re-initialise the static reference level at this absolute sample (e.g. probe start)."""
        with self._lock:
            self._resets.append(int(sample))
            self._resets.sort()

    def process(self, x: np.ndarray, n0: int) -> tuple[np.ndarray, np.ndarray]:
        """Feed contiguous samples. Returns (frame start samples, energy dB) for completed frames."""
        x = np.asarray(x, dtype=np.float64)
        if self._next_n is None or n0 != self._next_n:
            # First call or a gap: realign to the next frame boundary and restart state.
            skip = (-n0) % self.frame_len
            x = x[skip:]
            n0 += skip
            self._pending = np.zeros(0)
            self._pending_n0 = n0
            self._prev_block = None
            self._prev_z = None
            self._zi = None
        self._next_n = n0 + len(x)
        buf = np.concatenate([self._pending, x]) if self._pending.size else x
        start = self._pending_n0
        nfr = len(buf) // self.frame_len
        take = nfr * self.frame_len
        self._pending = buf[take:].copy()
        self._pending_n0 = start + take
        if nfr == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        return self._frames(buf[:take], start)

    def _frames(self, seg: np.ndarray, n_start: int):
        first = self._prev_block is None
        z, self._prev_block = mix_decimate(seg, n_start, self.fs, self.tones, self._prev_block)
        M = z.shape[1]
        if first and M > 1:
            # Without a previous block the first boxcar spans only 1 ms and doesn't null the
            # other tones (a 500 Hz offset is half a cycle there), so replace that sample.
            z[:, 0] = z[:, 1]
        # Motion = sample-to-sample change of the baseband at 1 kHz. Anything stationary
        # (background, or a hand that has stopped) contributes nothing, so no background
        # subtraction is needed and a push-and-hold doesn't leave a lingering tail.
        prev = z[:, :1] if self._prev_z is None else self._prev_z[:, None]
        d = np.diff(np.concatenate([prev, z], axis=1), axis=1)
        self._prev_z = z[:, -1].copy()
        # Normalise by each tone's static power (slow EMA of |z|^2): a relative measure,
        # independent of volume and per-tone response.
        p = np.abs(z) ** 2
        ref = np.empty_like(p)
        with self._lock:
            # A reset requested for a sample already processed applies at the start of this batch.
            cuts = [max(0, (r - n_start) // self.dec) for r in self._resets if r < n_start + len(seg)]
            self._resets = [r for r in self._resets if r >= n_start + len(seg)]
        bounds = [0] + sorted(set(c for c in cuts if 0 < c < M)) + [M]
        reset_first = any(c <= 0 for c in cuts)
        a = self.alpha
        for i in range(len(bounds) - 1):
            lo, hi = bounds[i], bounds[i + 1]
            if self._zi is None or i > 0 or (i == 0 and reset_first):
                self._zi = (1 - a) * p[:, lo : min(hi, lo + self.frame_dec)].mean(axis=1)
                if lo > 0 or reset_first:
                    d[:, lo] = 0  # the reset sample would otherwise see the probe switching on
            out, zf = lfilter([a], [1.0, -(1 - a)], p[:, lo:hi], axis=1, zi=self._zi[:, None])
            ref[:, lo:hi] = out
            self._zi = zf[:, 0]
        rel = (np.abs(d) ** 2) / (ref + 1e-20)
        e = rel.mean(axis=0).reshape(-1, self.frame_dec).mean(axis=1)
        db = 10 * np.log10(e + 1e-12)
        samples = n_start + self.frame_len * np.arange(len(db), dtype=np.int64)
        return samples, db


class EventDetector:
    """Hysteresis detector: start after min_on above floor+on, end after hang below floor+off."""

    def __init__(self, floor_db: float, cfg: dict, frame_len: int, fs: int):
        frame_s = frame_len / fs
        self.floor_db = floor_db
        self.on = floor_db + cfg["on_margin_db"]
        self.off = floor_db + cfg["off_margin_db"]
        self.min_on = max(1, round(cfg["min_on_s"] / frame_s))
        self.hang = max(1, round(cfg["hang_s"] / frame_s))
        self.merge = int(cfg["merge_s"] * fs)
        self.max_len = int(cfg["max_event_s"] * fs)
        self.frame_len = frame_len
        self.events: list[tuple[int, int, float]] = []
        self._pending: tuple[int, int, float] | None = None
        self._active = False
        self._run = 0
        self._run_start = 0
        self._run_peak = -np.inf
        self._start = 0
        self._last_above = 0
        self._below = 0
        self._peak = -np.inf

    def _close(self, end: int) -> None:
        ev = (self._start, end, float(self._peak))
        self._active, self._run, self._below = False, 0, 0
        if self._pending is not None and ev[0] - self._pending[1] <= self.merge:
            p = self._pending
            self._pending = (p[0], ev[1], max(p[2], ev[2]))
        else:
            if self._pending is not None:
                self.events.append(self._pending)
            self._pending = ev

    def update(self, samples: np.ndarray, db: np.ndarray) -> None:
        for s, e in zip(samples.tolist(), db.tolist()):
            if not self._active:
                if e >= self.on:
                    if self._run == 0:
                        self._run_start, self._run_peak = s, e
                    self._run += 1
                    self._run_peak = max(self._run_peak, e)
                    if self._run >= self.min_on:
                        self._active = True
                        self._start = self._run_start
                        self._peak = self._run_peak
                        self._last_above = s
                        self._below = 0
                else:
                    self._run = 0
            else:
                self._peak = max(self._peak, e)
                if e >= self.off:
                    self._last_above, self._below = s, 0
                else:
                    self._below += 1
                    if self._below >= self.hang:
                        self._close(self._last_above + self.frame_len)
                if self._active and s + self.frame_len - self._start >= self.max_len:
                    self._close(s + self.frame_len)
            if self._pending is not None and not self._active and s - self._pending[1] > self.merge:
                self.events.append(self._pending)
                self._pending = None

    def all_events(self) -> list[tuple[int, int, float]]:
        out = list(self.events)
        if self._pending is not None:
            out.append(self._pending)
        if self._active:
            out.append((self._start, self._last_above + self.frame_len, float(self._peak)))
        return out


class MotionMonitor:
    """Motion energy + detector, thread-safe. Feed it from the audio writer thread."""

    def __init__(self, fs: int, tones, qc_cfg: dict):
        self.fs = fs
        self.cfg = qc_cfg
        self.energy = MotionEnergy(fs, tones, qc_cfg.get("frame_s", 0.01), qc_cfg.get("static_tau_s", 1.0))
        self._lock = threading.Lock()
        self._s: list[np.ndarray] = []
        self._db: list[np.ndarray] = []
        self._span: tuple[int, int] | None = None
        self.floor_db: float | None = None
        self.detector: EventDetector | None = None
        self.last_db = float("nan")

    def reset_static_at(self, sample: int) -> None:
        self.energy.reset_static_at(sample)

    def set_floor_span(self, start: int, end: int) -> None:
        with self._lock:
            self._span = (int(start), int(end))
            self._maybe_start()

    def process(self, x: np.ndarray, n0: int) -> None:
        s, db = self.energy.process(x, n0)
        if len(s) == 0:
            return
        with self._lock:
            self._s.append(s)
            self._db.append(db)
            self.last_db = float(db[-1])
            if self.detector is not None:
                self.detector.update(s, db)
            else:
                self._maybe_start()

    def _maybe_start(self) -> None:
        if self.detector is not None or self._span is None or not self._s:
            return
        a, b = self._span
        s = np.concatenate(self._s)
        if s[-1] < b:
            return
        db = np.concatenate(self._db)
        in_span = (s >= a) & (s < b)
        if not in_span.any():
            return
        self.floor_db = float(np.median(db[in_span]))
        self.detector = EventDetector(self.floor_db, self.cfg, self.energy.frame_len, self.fs)
        after = s >= b
        self.detector.update(s[after], db[after])

    @property
    def ready(self) -> bool:
        return self.detector is not None

    def events(self) -> list[tuple[int, int, float]]:
        with self._lock:
            return self.detector.all_events() if self.detector else []

    def count_events(self, a: int, b: int) -> int:
        return sum(1 for (s, e, _) in self.events() if s < b and e > a)

    def frames(self) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            if not self._s:
                return np.zeros(0, dtype=np.int64), np.zeros(0)
            return np.concatenate(self._s), np.concatenate(self._db)
