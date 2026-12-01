"""Live sensing engine: probe out, mic in → motion onsets → gesture predictions.

Threads:
  audio callback   renders the probe, queues mic blocks                (Recorder)
  writer thread    high-pass → demodulate → ring buffer, detector, sonar columns (consumer below)
  inference thread cuts each window once its audio has arrived, classifies it
Everything the UI needs arrives on `self.events` (a queue of dicts) plus `self.sonar` (latest columns).

Timeline of one gesture (sample clock of the input stream):
  onset (detector, ~80 ms after the hand starts)  →  "onset" event: the UI reacts instantly
  onset + 0.9 s + 64 ms                            →  window complete → classify → "gesture" event
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque

import numpy as np

from echotouch.audio.probe import TxRenderer, build_probe
from echotouch.audio.recorder import Recorder, resolve_device
from echotouch.config import ToneConfig
from echotouch.dataset.windows import DopplerImager, WindowSpec
from echotouch.dsp.motion import MotionMonitor, mix_decimate
from echotouch.runtime.classifier import Classifier

RING_S = 8.0           # baseband history kept (s)
SONAR_HOP_S = 0.02     # sonar column every 20 ms


class Engine:
    def __init__(self, classifier: Classifier, tone_cfg: ToneConfig, collect_cfg: dict, sim: bool = False,
                 in_device=None, out_device=None, calib_s: float = 4.0):
        self.clf = classifier
        self.spec: WindowSpec = classifier.spec
        self.tone_cfg, self.qc = tone_cfg, dict(collect_cfg["qc"])
        self.fs = tone_cfg.fs
        self.dec = self.fs // 1000
        self.calib_s = calib_s
        self.events: queue.Queue = queue.Queue()
        self.status = "starting"
        self.error: str | None = None
        self.sim_mode = sim

        if sim:
            out_ch, in_idx, out_idx = 2, None, None
        else:
            from echotouch.audio.recorder import device_info

            in_idx, out_idx = resolve_device(in_device, "input"), resolve_device(out_device, "output")
            out_ch = 2 if device_info(out_idx)["max_output_channels"] >= 2 else 1
        loop, self.table = build_probe(tone_cfg, out_ch)
        self.renderer = TxRenderer(loop, self.fs, tone_cfg.fade_s)
        self.tones = np.array([t["freq"] for t in self.table], dtype=np.int64)
        self.sim = None
        if sim:
            from echotouch.audio.sim import Simulator

            self.sim = Simulator(self.fs, self.table, self.renderer, 1, seed=1)
        self.recorder = Recorder(fs=self.fs, blocksize=tone_cfg.blocksize, in_channels=1, renderer=self.renderer,
                                 out_path=None, highpass_hz=tone_cfg.highpass_hz, in_device=in_idx,
                                 out_device=out_idx, sim=self.sim)
        self.monitor = MotionMonitor(self.fs, self.tones, self.qc)
        self.recorder.consumers.append(self._consume)

        self.imager = DopplerImager(list(self.tones), [t["channel"] for t in self.table], self.spec)
        K, N = len(self.tones), int(RING_S * 1000)
        self._ring = np.zeros((K, N), dtype=np.complex64)
        self._bb_count = 0               # baseband samples written so far (absolute)
        self._prev_block = None
        self._lock = threading.Lock()

        # Detection bookkeeping.
        self._last_onset = -10**12
        self._pending: deque = deque()   # onset samples waiting for their audio
        self._jobs: queue.Queue = queue.Queue()
        self.refractory_s = self.spec.win_s - self.spec.pre_s   # one window per gesture

        # Sonar display: per-speaker Doppler column every 20 ms.
        self.sonar: deque = deque(maxlen=int(8 / SONAR_HOP_S))
        self._next_sonar = 0
        self._sonar_win = np.hanning(128).astype(np.float32)
        self.level_db = -99.0            # motion energy above the room's floor (dB)
        self._running = False

    # ---- lifecycle -------------------------------------------------------------------------------
    def start(self) -> None:
        self._running = True
        threading.Thread(target=self._infer_loop, name="infer", daemon=True).start()
        self.recorder.start()
        threading.Thread(target=self._calibrate, name="calibrate", daemon=True).start()

    def stop(self) -> None:
        self._running = False
        self._jobs.put(None)
        try:
            self.renderer.probe_off()
            time.sleep(self.tone_cfg.fade_s + 0.1)
        finally:
            self.recorder.stop()

    def _calibrate(self) -> None:
        try:
            self.status = "calibrating"
            self.renderer.probe_on()
            time.sleep(self.tone_cfg.fade_s)
            self.monitor.reset_static_at(self.recorder.sample_now())
            time.sleep(1.0)
            a = self.recorder.sample_now()
            time.sleep(self.calib_s)
            self.monitor.set_floor_span(a, self.recorder.sample_now())
            t0 = time.monotonic()
            while not self.monitor.ready and time.monotonic() - t0 < 3:
                time.sleep(0.05)
            if not self.monitor.ready:
                raise RuntimeError("no audio from the microphone (permission?)")
            self.status = "ready"
            self.events.put({"type": "ready", "floor_db": self.monitor.floor_db})
        except Exception as e:  # noqa: BLE001
            self.error = str(e)
            self.status = "error"
            self.events.put({"type": "error", "message": str(e)})

    # ---- writer thread ---------------------------------------------------------------------------
    def _consume(self, x: np.ndarray, n0: int) -> None:
        self.monitor.process(x, n0)
        x = x[: len(x) // self.dec * self.dec]
        z, self._prev_block = mix_decimate(x.astype(np.float64), n0 - n0 % self.dec, self.fs, self.tones,
                                           self._prev_block)
        z = z.astype(np.complex64)
        m = z.shape[1]
        with self._lock:
            N = self._ring.shape[1]
            i = self._bb_count % N
            if i + m <= N:
                self._ring[:, i : i + m] = z
            else:
                k = N - i
                self._ring[:, i:] = z[:, :k]
                self._ring[:, : m - k] = z[:, k:]
            self._bb_count += m
        if self.monitor.ready:
            self.level_db = (self.monitor.last_db - self.monitor.floor_db) if self.monitor.floor_db is not None else -99.0
            self._detect()
        self._sonar_columns()
        self._dispatch_ready_windows()

    def _detect(self) -> None:
        if self.status != "ready":
            return
        for s, e, peak in self.monitor.events()[-3:]:
            if s > self._last_onset + int(self.refractory_s * self.fs):
                self._last_onset = s
                self._pending.append(s)
                self.events.put({"type": "onset", "t": time.monotonic(), "sample": s})

    def _dispatch_ready_windows(self) -> None:
        sp, im = self.spec, self.imager
        while self._pending:
            onset = self._pending[0]
            start_bb = (onset - int(sp.pre_s * self.fs)) // self.dec
            a = start_bb - im.pad - im.static_n          # first baseband sample needed
            b = start_bb - im.pad + im.span               # one past the last
            if self._bb_count < b:
                return
            self._pending.popleft()
            seg = self._read(a, b)
            if seg is not None:
                self._jobs.put((onset, seg))

    def _read(self, a: int, b: int) -> np.ndarray | None:
        with self._lock:
            N = self._ring.shape[1]
            if a < self._bb_count - N or a < 0:
                return None
            idx = np.arange(a, b) % N
            return self._ring[:, idx].copy()

    def _sonar_columns(self) -> None:
        hop = int(SONAR_HOP_S * 1000)
        while self._bb_count >= self._next_sonar + 1128:
            end = self._next_sonar + 1128
            seg = self._read(end - 1128, end)
            self._next_sonar += hop
            if seg is None:
                continue
            static = seg[:, :1000].mean(axis=1, keepdims=True)
            d = (seg[:, 1000:] - static) * self._sonar_win
            P = np.abs(np.fft.fftshift(np.fft.fft(d, self.spec.nfft, axis=1), axes=1)) ** 2
            P /= (np.abs(static) ** 2 + 1e-20)
            V = np.einsum("kvf,kf->kv", self.imager.W, P)
            col = np.stack([V[[i for i, g in enumerate(self.imager.group) if g == gg] or slice(None)].mean(0)
                            for gg in (0, 1)])
            self.sonar.append(10 * np.log10(col + 1e-12).astype(np.float32))

    # ---- inference thread ------------------------------------------------------------------------
    def _infer_loop(self) -> None:
        while self._running:
            job = self._jobs.get()
            if job is None:
                return
            onset, seg = job
            try:
                img = self.imager.from_raw_pre(seg)
                if img is None:
                    continue
                probs = self.clf.predict(img)
                k = int(np.argmax(probs))
                self.events.put({"type": "gesture", "t": time.monotonic(), "onset": onset, "label": self.clf.classes[k],
                                 "prob": float(probs[k]), "probs": dict(zip(self.clf.classes, map(float, probs))),
                                 "latency_s": (self.recorder.sample_now() - onset) / self.fs})
            except Exception as e:  # noqa: BLE001
                self.events.put({"type": "error", "message": f"classifier: {e!r}"})

    # ---- testing ---------------------------------------------------------------------------------
    def simulate(self, label: str) -> None:
        """--sim only: make the simulated hand perform a motion (exercises the whole pipeline)."""
        if self.sim is not None:
            self.sim.on_event({"type": "cue", "kind": "gesture", "label": label, "sample": self.recorder.sample_now()})
