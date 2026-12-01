"""Transmit side: multi-tone CW probe (stereo split, Schroeder phases), chirps, renderer."""

from __future__ import annotations

import threading
from functools import reduce
from math import gcd

import numpy as np

from echotouch.config import ToneConfig


def schroeder_phases(n: int) -> np.ndarray:
    """Schroeder phases: low crest factor for a flat multi-tone."""
    k = np.arange(1, n + 1)
    return -np.pi * k * (k - 1) / n


def loop_length(fs: int, tones: list[int]) -> int:
    """Shortest sample count after which every tone completes a whole number of cycles."""
    g = reduce(gcd, [int(t) for t in tones], int(fs))
    return int(fs) // g


def tone_wave(freq: int, n: np.ndarray, fs: int, phase: float) -> np.ndarray:
    """cos(2*pi*f*n/fs + phase), with the phase argument reduced exactly in integers."""
    return np.cos(2 * np.pi * ((int(freq) * n) % fs) / fs + phase)


def build_probe(cfg: ToneConfig, out_channels: int) -> tuple[np.ndarray, list[dict]]:
    """Return (loop [L, out_channels] float32, tone table).

    The loop is seamless: playing it back-to-back is identical to continuous synthesis.
    Output sample n carries cos(2*pi*f*n/fs + phase) for each tone on its channel.
    """
    if out_channels >= 2 and cfg.right:
        groups = [cfg.left, cfg.right]
    else:
        groups = [cfg.all_tones]
    L = loop_length(cfg.fs, cfg.all_tones)
    n = np.arange(L, dtype=np.int64)
    loop = np.zeros((L, out_channels), dtype=np.float64)
    peak = 10 ** (cfg.probe_peak_dbfs / 20)
    table: list[dict] = []
    for ch, tones in enumerate(groups):
        if not tones:
            continue
        phases = schroeder_phases(len(tones))
        sig = sum(tone_wave(f, n, cfg.fs, p) for f, p in zip(tones, phases))
        scale = peak / float(np.max(np.abs(sig)))
        loop[:, ch] = sig * scale
        for f, p in zip(tones, phases):
            table.append({"freq": int(f), "channel": ch, "phase": float(p), "amplitude": scale})
    return loop.astype(np.float32), table


def make_chirp(fs: int, f0: float, f1: float, dur: float, dbfs: float, fade_s: float = 0.01) -> np.ndarray:
    t = np.arange(int(dur * fs)) / fs
    x = np.sin(2 * np.pi * (f0 * t + (f1 - f0) * t**2 / (2 * dur)))
    nf = max(1, int(fade_s * fs))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, nf))
    x[:nf] *= ramp
    x[-nf:] *= ramp[::-1]
    return (x * 10 ** (dbfs / 20)).astype(np.float32)


def make_beep(fs: int, hz: float = 1000.0, ms: float = 60.0, dbfs: float = -26.0, ramp_ms: float = 10.0) -> np.ndarray:
    """Short audible cue tone with raised-cosine ramps (no spectral splatter near the probe band).

    It sits far below the 15 kHz high-pass, so it is removed from saved audio and from the
    motion measure. Any speaker nonlinearity it causes is checked by the hardware check.
    """
    n = int(fs * ms / 1000)
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * hz * t)
    nr = max(1, int(fs * ramp_ms / 1000))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, nr))
    x[:nr] *= ramp
    x[-nr:] *= ramp[::-1]
    return (x * 10 ** (dbfs / 20)).astype(np.float32)


class TxRenderer:
    """Real-time output: looping probe with click-free gain ramps, plus one-shot sounds."""

    def __init__(self, loop: np.ndarray, fs: int, fade_s: float):
        self.loop = loop
        self.L = len(loop)
        self.channels = loop.shape[1]
        self._pos = 0
        self._gain = 0.0
        self._target = 0.0
        self._step = 1.0 / max(1.0, fade_s * fs)
        self._oneshot: np.ndarray | None = None
        self._os_pos = 0
        self._os_tag = None
        self.frames_rendered = 0  # = the input sample index of the same duplex callback
        self.oneshot_starts: dict = {}  # tag -> output frame where that one-shot started
        self._lock = threading.Lock()

    def probe_on(self) -> None:
        with self._lock:
            self._target = 1.0

    def probe_off(self) -> None:
        with self._lock:
            self._target = 0.0

    @property
    def probe_gain(self) -> float:
        return self._gain

    def play_oneshot(self, mono: np.ndarray, channel: int | None = None, tag=None) -> None:
        """Play once on one channel (None = all channels). If `tag` is given, the output frame
        where it starts is stored in `oneshot_starts[tag]` (exact cue timing)."""
        arr = np.zeros((len(mono), self.channels), dtype=np.float32)
        if channel is None:
            arr[:] = mono[:, None]
        else:
            arr[:, min(channel, self.channels - 1)] = mono
        with self._lock:
            self._oneshot, self._os_pos, self._os_tag = arr, 0, tag

    @property
    def oneshot_active(self) -> bool:
        return self._oneshot is not None

    def render(self, frames: int) -> np.ndarray:
        with self._lock:
            idx = (self._pos + np.arange(frames)) % self.L
            self._pos = (self._pos + frames) % self.L
            steps = self._step * np.arange(1, frames + 1)
            if self._target >= self._gain:
                g = np.minimum(self._target, self._gain + steps)
            else:
                g = np.maximum(self._target, self._gain - steps)
            self._gain = float(g[-1])
            out = self.loop[idx] * g[:, None].astype(np.float32)
            if self._oneshot is not None:
                if self._os_pos == 0 and self._os_tag is not None:
                    self.oneshot_starts[self._os_tag] = self.frames_rendered
                seg = self._oneshot[self._os_pos : self._os_pos + frames]
                out[: len(seg)] += seg
                self._os_pos += frames
                if self._os_pos >= len(self._oneshot):
                    self._oneshot = None
            self.frames_rendered += frames
        return out.astype(np.float32, copy=False)
