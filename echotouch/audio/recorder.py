"""Full-duplex audio: plays the probe and records the mic on one stream and one sample clock.

Sample index 0 is the first recorded input sample. Every event timestamp in a session is
an index on this clock (see `sample_now` / `sample_at`), so audio and events never need
separate synchronisation.
"""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, sosfilt_zi

from echotouch.audio.probe import TxRenderer


def resolve_device(spec: str | int | None, kind: str) -> int:
    """Device by index, by case-insensitive name substring, or the system default."""
    import sounddevice as sd

    if spec is None:
        idx = sd.default.device[0 if kind == "input" else 1]
        if idx is None or idx < 0:
            raise RuntimeError(f"no default {kind} device")
        return int(idx)
    if isinstance(spec, int) or str(spec).isdigit():
        return int(spec)
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    for i, d in enumerate(sd.query_devices()):
        if str(spec).lower() in d["name"].lower() and d[key] > 0:
            return i
    raise RuntimeError(f"no {kind} device matching {spec!r}; run `python -m echotouch.collect devices`")


def device_info(idx: int) -> dict:
    import sounddevice as sd

    d = sd.query_devices(idx)
    return {
        "index": idx,
        "name": d["name"],
        "max_input_channels": d["max_input_channels"],
        "max_output_channels": d["max_output_channels"],
        "default_samplerate": d["default_samplerate"],
    }


class Recorder:
    def __init__(
        self,
        *,
        fs: int,
        blocksize: int,
        in_channels: int,
        renderer: TxRenderer,
        out_path: Path | None = None,
        highpass_hz: float | None = None,
        subtype: str = "PCM_24",
        in_device: int | None = None,
        out_device: int | None = None,
        sim=None,
    ):
        self.fs = fs
        self.blocksize = blocksize
        self.in_channels = in_channels
        self.renderer = renderer
        self.out_path = Path(out_path) if out_path else None
        self.subtype = subtype
        self.in_device = in_device
        self.out_device = out_device
        self.sim = sim
        self.consumers: list[Callable[[np.ndarray, int], None]] = []
        self.on_status: Callable[[str, int], None] | None = None
        self._sos = butter(8, highpass_hz, btype="highpass", fs=fs, output="sos") if highpass_hz else None
        self._zi = None
        self._q: queue.Queue = queue.Queue()
        self._count = 0
        self._clock = (0, time.monotonic())
        self._clock_lock = threading.Lock()
        self._stream = None
        self._writer: threading.Thread | None = None
        self._sf: sf.SoundFile | None = None
        self.samples_written = 0
        self.status_count = 0
        self.clip_count = 0
        self.peak = 0.0
        self.error: BaseException | None = None
        self.running = False

    # ---- clock -------------------------------------------------------------------------
    def sample_at(self, t_monotonic: float) -> int:
        """Input-sample index corresponding to a time.monotonic() value."""
        with self._clock_lock:
            n, t = self._clock
        if not self.running:
            return n
        return int(n + (t_monotonic - t) * self.fs)

    def sample_now(self) -> int:
        return self.sample_at(time.monotonic())

    # ---- lifecycle ---------------------------------------------------------------------
    def start(self) -> None:
        if self.out_path:
            self._sf = sf.SoundFile(
                str(self.out_path), "w", samplerate=self.fs, channels=self.in_channels, subtype=self.subtype
            )
        self._writer = threading.Thread(target=self._write_loop, name="audio-writer", daemon=True)
        self._writer.start()
        if self.sim is not None:
            from echotouch.audio.sim import SimStream

            self._stream = SimStream(
                self.sim, self.fs, self.blocksize, self.in_channels, self.renderer.channels, self._callback
            )
        else:
            import sounddevice as sd

            self._stream = sd.Stream(
                samplerate=self.fs,
                blocksize=self.blocksize,
                device=(self.in_device, self.out_device),
                channels=(self.in_channels, self.renderer.channels),
                dtype="float32",
                latency="low",
                callback=self._callback,
            )
        self.running = True
        with self._clock_lock:
            self._clock = (0, time.monotonic())
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        self.running = False
        self._q.put(None)
        if self._writer is not None:
            self._writer.join(timeout=30)
            self._writer = None
        if self._sf is not None:
            self._sf.close()
            self._sf = None

    # ---- audio thread ------------------------------------------------------------------
    def _callback(self, indata, outdata, frames, time_info, status) -> None:
        outdata[:] = self.renderer.render(frames)
        n0 = self._count
        self._count += frames
        with self._clock_lock:
            self._clock = (self._count, time.monotonic())
        self._q.put_nowait((n0, indata.copy(), str(status) if status else ""))

    # ---- writer thread -----------------------------------------------------------------
    def _write_loop(self) -> None:
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                n0, x, status = item
                if status:
                    self.status_count += 1
                    if self.on_status:
                        self.on_status(status, n0)
                pk = float(np.max(np.abs(x))) if x.size else 0.0
                self.peak = max(self.peak, pk)
                if pk >= 0.999:
                    self.clip_count += 1
                    if self.on_status and self.clip_count <= 20:
                        self.on_status("input clip", n0)
                y = x.astype(np.float64)
                if self._sos is not None:
                    if self._zi is None:
                        self._zi = np.zeros((self._sos.shape[0], 2, y.shape[1]))
                        self._zi[:] = sosfilt_zi(self._sos)[:, :, None] * y[0][None, None, :]
                    y, self._zi = sosfilt(self._sos, y, axis=0, zi=self._zi)
                if self._sf is not None:
                    self._sf.write(y.astype(np.float32))
                self.samples_written += len(y)
                mono = y[:, 0]
                for c in self.consumers:
                    c(mono, n0)
        except BaseException as e:  # surfaced to the UI / CLI
            self.error = e
            raise
