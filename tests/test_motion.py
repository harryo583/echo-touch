import numpy as np

from echotouch.audio.probe import build_probe, tone_wave
from echotouch.config import load_collect, load_tones
from echotouch.dsp.motion import MotionMonitor

C = 343.0


def synth(seconds, motions, fs=48000, seed=0):
    """Mic signal: direct path + a hand echo whose path length changes during `motions`."""
    cfg = load_tones()
    _, table = build_probe(cfg, 2)
    n = np.arange(int(seconds * fs), dtype=np.int64)
    L = np.full(len(n), 0.6)
    for t0, dur, amp in motions:
        u = (n / fs - t0) / dur
        m = (u >= 0) & (u <= 1)
        L[m] += amp * np.sin(np.pi * u[m])
    x = np.zeros(len(n))
    for t in table:
        x += 0.4 * t["amplitude"] * tone_wave(t["freq"], n, fs, t["phase"])
        ph = 2 * np.pi * ((t["freq"] * n) % fs) / fs + t["phase"] - 2 * np.pi * t["freq"] * L / C
        x += 0.03 * t["amplitude"] * np.cos(ph)
    x += np.random.default_rng(seed).normal(0, 2e-4, len(n))
    return x, [t["freq"] for t in table]


def run(x, tones, chunk, floor=(0.5, 4.0)):
    fs = 48000
    mon = MotionMonitor(fs, tones, load_collect()["qc"])
    mon.reset_static_at(0)
    mon.set_floor_span(int(floor[0] * fs), int(floor[1] * fs))
    for i in range(0, len(x), chunk):
        mon.process(x[i : i + chunk], i)
    return mon


def test_detects_each_motion_once_and_nothing_when_still():
    fs = 48000
    motions = [(6.0, 0.5, -0.1), (9.0, 0.3, -0.05), (12.0, 0.6, 0.1)]
    x, tones = synth(15, motions)
    ev = run(x, tones, 480).events()
    assert len(ev) == 3, ev
    for (s, e, _), (t0, dur, _) in zip(ev, motions):
        assert s / fs < t0 + dur and e / fs > t0
    x2, _ = synth(10, [])
    assert run(x2, tones, 480).events() == []


def test_streaming_matches_offline_chunking():
    x, tones = synth(10, [(6.0, 0.5, -0.1)])
    a = run(x, tones, 480)
    b = run(x, tones, 480_000)
    c = run(x, tones, 1234)
    assert a.events() == b.events() == c.events()
    assert np.allclose(a.frames()[1], b.frames()[1])


def test_relative_thresholds_are_gain_invariant():
    x, tones = synth(10, [(6.0, 0.5, -0.1)])
    e1 = run(x, tones, 4800).events()
    e2 = run(0.1 * x, tones, 4800).events()
    assert len(e1) == len(e2) == 1
    assert abs(e1[0][0] - e2[0][0]) <= 960


def test_push_and_hold_ends_promptly():
    """A hand that moves and then stays put must not keep the event open."""
    fs = 48000
    cfg = load_tones()
    _, table = build_probe(cfg, 2)
    n = np.arange(12 * fs, dtype=np.int64)
    t = n / fs
    L = 0.6 - 0.1 * np.clip((t - 6.0) / 0.5, 0, 1)  # moves 10 cm over 0.5 s, then holds
    x = np.zeros(len(n))
    for tt in table:
        x += 0.4 * tt["amplitude"] * tone_wave(tt["freq"], n, fs, tt["phase"])
        ph = 2 * np.pi * ((tt["freq"] * n) % fs) / fs + tt["phase"] - 2 * np.pi * tt["freq"] * L / C
        x += 0.03 * tt["amplitude"] * np.cos(ph)
    x += np.random.default_rng(0).normal(0, 2e-4, len(n))
    ev = run(x, [tt["freq"] for tt in table], 4800).events()
    assert len(ev) == 1 and ev[0][1] / fs < 6.8, ev
