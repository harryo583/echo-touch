"""Simulated audio device, for testing the pipeline without speakers or a microphone.

It feeds the transmitted signal back as a direct path and a static echo, adds noise, and
adds a moving-hand echo whose path length changes whenever a gesture cue is logged.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from echotouch.audio.probe import TxRenderer

C = 343.0

# (duration s, function of u in [0,1] -> path-length change in metres)
_PROFILES = {
    "tap": (0.3, lambda u: -0.06 * np.sin(np.pi * u)),
    "double_tap": (0.7, lambda u: -0.05 * np.abs(np.sin(2 * np.pi * u))),
    "push": (0.6, lambda u: -0.12 * np.sin(np.pi * u)),
    "pull": (0.6, lambda u: 0.12 * np.sin(np.pi * u)),
}
_DEFAULT = (0.8, lambda u: 0.06 * np.sin(2 * np.pi * u))


class Simulator:
    def __init__(self, fs: int, tone_table: list[dict], renderer: TxRenderer, in_channels: int, seed: int = 0):
        self.fs = fs
        self.table = tone_table
        self.renderer = renderer
        self.in_channels = in_channels
        self.rng = np.random.default_rng(seed)
        self.motions: list[tuple[int, int, object]] = []
        self._lock = threading.Lock()
        self._prev_out = None

    def on_event(self, ev: dict) -> None:
        if ev.get("type") != "cue":
            return
        kind = ev.get("kind")
        if kind == "gesture" or (kind == "random" and self.rng.random() < 0.8):
            dur, f = _PROFILES.get(ev.get("label"), _DEFAULT)
            start = ev["sample"] + int(self.rng.uniform(0.2, 0.6) * self.fs)
            with self._lock:
                self.motions.append((start, int(dur * self.fs), f))

    def _path(self, n: np.ndarray) -> np.ndarray:
        L = np.full(len(n), 0.6)
        with self._lock:
            motions = list(self.motions)
        for start, dur, f in motions:
            u = (n - start) / dur
            m = (u >= 0) & (u <= 1)
            if m.any():
                L[m] += f(u[m])
        return L

    def make_input(self, n0: int, frames: int, prev_out: np.ndarray) -> np.ndarray:
        n = n0 + np.arange(frames, dtype=np.int64)
        x = 0.4 * prev_out.sum(axis=1).astype(np.float64)
        g = self.renderer.probe_gain
        if g > 0:
            L = self._path(n)
            for t in self.table:
                f = t["freq"]
                ph = 2 * np.pi * ((f * n) % self.fs) / self.fs + t["phase"] - 2 * np.pi * f * L / C
                x += g * t["amplitude"] * 0.03 * np.cos(ph)
        x += self.rng.normal(0, 2e-4, frames)
        out = np.repeat(x[:, None], self.in_channels, axis=1)
        return out.astype(np.float32)


class SimStream:
    """Duck-types the parts of sounddevice.Stream that Recorder uses, paced in real time."""

    def __init__(self, sim: Simulator, fs: int, blocksize: int, in_ch: int, out_ch: int, callback):
        self.sim, self.fs, self.bs = sim, fs, blocksize
        self.in_ch, self.out_ch = in_ch, out_ch
        self.callback = callback
        self._run = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._run = True
        self._thread = threading.Thread(target=self._loop, name="sim-stream", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        t0 = time.monotonic()
        n = 0
        prev_out = np.zeros((self.bs, self.out_ch), dtype=np.float32)
        while self._run:
            indata = self.sim.make_input(n, self.bs, prev_out)
            outdata = np.zeros((self.bs, self.out_ch), dtype=np.float32)
            self.callback(indata, outdata, self.bs, None, None)
            prev_out = outdata
            n += self.bs
            delay = t0 + n / self.fs - time.monotonic()
            if delay > 0:
                time.sleep(delay)

    def stop(self) -> None:
        self._run = False
        if self._thread is not None:
            self._thread.join(timeout=5)

    def close(self) -> None:
        pass
