import numpy as np

from echotouch.audio.probe import TxRenderer, build_probe, loop_length, tone_wave
from echotouch.config import load_tones


def test_loop_is_seamless_and_matches_convention():
    cfg = load_tones()
    loop, table = build_probe(cfg, 2)
    assert loop_length(cfg.fs, cfg.all_tones) == len(loop)
    n = np.arange(5 * len(loop), dtype=np.int64)
    tiled = np.tile(loop, (5, 1))
    for ch in (0, 1):
        ref = sum(t["amplitude"] * tone_wave(t["freq"], n, cfg.fs, t["phase"]) for t in table if t["channel"] == ch)
        assert np.allclose(tiled[:, ch], ref, atol=1e-6)


def test_stereo_split_and_peak_level():
    cfg = load_tones()
    loop, table = build_probe(cfg, 2)
    assert {t["freq"] for t in table if t["channel"] == 0} == set(cfg.left)
    assert {t["freq"] for t in table if t["channel"] == 1} == set(cfg.right)
    peak = 10 ** (cfg.probe_peak_dbfs / 20)
    assert np.allclose(np.abs(loop).max(axis=0), peak, rtol=1e-5)


def test_mono_fallback_puts_all_tones_on_one_channel():
    cfg = load_tones()
    _, table = build_probe(cfg, 1)
    assert {t["channel"] for t in table} == {0}
    assert sorted(t["freq"] for t in table) == cfg.all_tones


def test_renderer_fades_and_continues_phase():
    cfg = load_tones()
    loop, _ = build_probe(cfg, 2)
    r = TxRenderer(loop, cfg.fs, fade_s=0.01)
    assert np.all(r.render(480) == 0)
    r.probe_on()
    out = np.concatenate([r.render(480) for _ in range(10)])
    n_fade = int(0.01 * cfg.fs)
    assert abs(out[0]).max() < 0.01 and r.probe_gain == 1.0
    start = 480  # stream position of `out`
    expect = np.tile(loop, (60, 1))[start + n_fade : start + len(out)]
    assert np.allclose(out[n_fade:], expect, atol=1e-6)
