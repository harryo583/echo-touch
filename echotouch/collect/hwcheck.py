"""Hardware check (PLAN.md §11, Phase 0). Run it before collecting any data.

Plays and records (unfiltered, so audible buzz can be measured):
  silence → chirp on each speaker → probe (keep still and quiet) → probe (talk normally)
Then reports:
  - each speaker's response at 16–23 kHz (to choose the tone grid)
  - SNR of each configured tone
  - audible buzz: rise in broadband < 15 kHz power, and intermodulation peaks
  - stability of the direct-path phase (clock coherence)
  - whether the input has AGC/processing (tone level change while talking)
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import welch

from echotouch.audio.probe import TxRenderer, build_probe, make_chirp
from echotouch.audio.recorder import Recorder, device_info, resolve_device
from echotouch.collect.session import write_json
from echotouch.config import ToneConfig
from echotouch.dsp.motion import demod_baseband


def _psd(x, fs, nperseg):
    f, p = welch(x, fs=fs, nperseg=min(nperseg, len(x)))
    return f, p


def run_hwcheck(
    tone_cfg: ToneConfig,
    out_root: Path,
    in_device=None,
    out_device=None,
    quiet_s: float = 20.0,
    sim: bool = False,
    on_step=None,
    quiet_output: bool = False,
    beep_cfg: dict | None = None,
    qc_cfg: dict | None = None,
) -> dict:
    """Run the check. `on_step(text)` receives each instruction (for a UI);
    `quiet_output` suppresses the printed report."""
    fs = tone_cfg.fs

    def say(msg: str) -> None:
        print(msg, flush=True)
        if on_step:
            on_step(msg)

    if sim:
        devices = {"input": {"name": "simulator"}, "output": {"name": "simulator"}}
        out_ch, in_idx, out_idx = 2, None, None
    else:
        in_idx = resolve_device(in_device, "input")
        out_idx = resolve_device(out_device, "output")
        devices = {"input": device_info(in_idx), "output": device_info(out_idx)}
        out_ch = 2 if devices["output"]["max_output_channels"] >= 2 else 1
    loop, table = build_probe(tone_cfg, out_ch)
    rend = TxRenderer(loop, fs, tone_cfg.fade_s)
    simulator = None
    if sim:
        from echotouch.audio.sim import Simulator

        simulator = Simulator(fs, table, rend, 1)
    out_dir = out_root / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = Recorder(
        fs=fs,
        blocksize=tone_cfg.blocksize,
        in_channels=1,
        renderer=rend,
        out_path=out_dir / "raw.wav",
        highpass_hz=None,
        in_device=in_idx,
        out_device=out_idx,
        sim=simulator,
    )
    seg: dict[str, tuple[int, int]] = {}

    def span(name, seconds, msg=None):
        if msg:
            say(msg)
        a = rec.sample_now()
        time.sleep(seconds)
        seg[name] = (a, rec.sample_now())

    print("Input :", devices["input"]["name"])
    print("Output:", devices["output"]["name"], f"({out_ch} ch)")
    print("Set the laptop volume to the level you will use for collection (e.g. 50–70%).")
    print("Keep your hands away from the laptop and stay quiet until asked to talk.\n", flush=True)
    rec.start()
    try:
        time.sleep(0.5)
        span("silence", 3.0, "1/5 Background noise (3 s)…")
        chirp = make_chirp(fs, 16000, 23000, 1.0, -12)
        for ch in range(out_ch):
            name = "LR"[ch] if out_ch == 2 else "mono"
            say(f"2/5 Chirp on speaker {name}…")
            rend.play_oneshot(chirp, ch)
            span(f"chirp_{name}", 1.0)
            time.sleep(0.4)
        say(f"3/5 Probe on. Stay still and quiet ({quiet_s:.0f} s). Listen: can you hear a tone or buzz?")
        rend.probe_on()
        time.sleep(tone_cfg.fade_s + 1.0)
        span("probe_quiet", quiet_s)
        if beep_cfg:
            # Cue beeps over the running probe: they must not look like motion (speaker nonlinearity).
            from echotouch.audio.probe import make_beep

            beep = make_beep(fs, beep_cfg["beep_hz"], beep_cfg["beep_ms"], beep_cfg["beep_dbfs"])
            say("3/5 A few beeps. Stay still.")
            a = rec.sample_now()
            for _ in range(6):
                rend.play_oneshot(beep, None)
                time.sleep(0.8)
            seg["probe_beeps"] = (a, rec.sample_now())
        span("probe_talk", 6.0, "4/5 Now TALK normally for 6 s (keep your hands still)…")
        say("5/5 Analysing…")
        rend.probe_off()
        time.sleep(tone_cfg.fade_s + 0.3)
    finally:
        rec.stop()

    x, _ = sf.read(str(out_dir / "raw.wav"), dtype="float64", always_2d=True)
    x = x[:, 0]

    def cut(name, margin=0.1):
        a, b = seg[name]
        m = int(margin * fs)
        return x[a + m : b - m], a + m

    report: dict = {"devices": devices, "tones": table, "dir": str(out_dir), "quiet_s": quiet_s}
    report["input_peak"] = float(np.max(np.abs(x))) if x.size else 0.0
    report["input_rms_silence_dbfs"] = float(10 * np.log10(np.mean(cut("silence")[0] ** 2) + 1e-20))
    # An all-but-zero input almost always means microphone permission was not granted.
    report["mic_silent"] = report["input_peak"] < 1e-4

    # Speaker response, 16–23 kHz, in dB above the silent background.
    sil, _ = cut("silence")
    f10, p_sil10 = _psd(sil, fs, 4800)
    grid = np.arange(16000, 23001, 500)
    resp = {}
    for name in [k for k in seg if k.startswith("chirp_")]:
        c, _ = cut(name, 0.05)
        _, pc = _psd(c, fs, 4800)
        row = []
        for g in grid:
            m = np.abs(f10 - g) <= 100
            row.append(float(10 * np.log10(pc[m].mean() / max(p_sil10[m].mean(), 1e-20))))
        resp[name.split("_", 1)[1]] = row
    report["chirp_response_db"] = {"freqs": grid.tolist(), **resp}

    # Per-tone SNR: tone power vs noise in a 500 Hz band (≈ the demodulator bandwidth).
    q, q0 = cut("probe_quiet")
    f1, pq = _psd(q, fs, fs)
    df = f1[1] - f1[0]
    tones = [t["freq"] for t in table]
    noise_mask = (f1 > 17000) & (f1 < 22800)
    for t in tones:
        noise_mask &= np.abs(f1 - t) > 150
    noise_density = float(np.median(pq[noise_mask]))
    snr = {}
    for t in table:
        m = np.abs(f1 - t["freq"]) <= 3
        p_tone = float(pq[m].sum() * df)
        snr[t["freq"]] = float(10 * np.log10(p_tone / (noise_density * 500 + 1e-30)))
    report["tone_snr_db"] = snr

    # Buzz: broadband rise below 15 kHz, and intermodulation peaks at multiples of 500 Hz.
    _, ps1 = _psd(sil, fs, fs)
    band = (f1 > 100) & (f1 < 15000)
    report["buzz_broadband_rise_db"] = float(10 * np.log10(pq[band].sum() / max(ps1[band].sum(), 1e-30)))
    peaks = []
    for g in range(500, 15500, 500):
        m = np.abs(f1 - g) <= 3
        rise = float(10 * np.log10(pq[m].max() / max(ps1[m].max(), 1e-30)))
        if rise > 10:
            peaks.append({"freq": g, "rise_db": round(rise, 1)})
    report["buzz_im_peaks"] = peaks

    # Direct-path phase drift and AGC.
    z = demod_baseband(q, fs, tones, n0=q0)
    zs = z[:, : z.shape[1] // 100 * 100].reshape(len(tones), -1, 100).mean(axis=2)  # 10 Hz
    tt = np.arange(zs.shape[1]) / 10.0
    drift, amp_cv = {}, {}
    for i, t in enumerate(tones):
        ph = np.unwrap(np.angle(zs[i]))
        drift[t] = float(abs(np.polyfit(tt, ph, 1)[0]) * 60) if len(tt) > 2 else float("nan")
        amp_cv[t] = float(np.std(np.abs(zs[i])) / (np.mean(np.abs(zs[i])) + 1e-20))
    report["phase_drift_rad_per_min"] = drift
    report["static_amplitude_cv"] = amp_cv
    talk, t0 = cut("probe_talk")
    zt = demod_baseband(talk, fs, tones, n0=t0)
    agc = {t: float(20 * np.log10(np.abs(zt[i]).mean() / (np.abs(z[i]).mean() + 1e-20))) for i, t in enumerate(tones)}
    report["talk_level_change_db"] = agc

    if "probe_beeps" in seg:
        report.update(_beep_artifact(x, fs, tones, seg, tone_cfg, qc_cfg or {}))

    # Verdicts against the Phase 0 gate.
    per_ch: dict[int, int] = {}
    for t in table:
        per_ch.setdefault(t["channel"], 0)
        per_ch[t["channel"]] += snr[t["freq"]] >= 30
    verdict = {
        "snr_ok": all(v >= min(4, sum(1 for t in table if t["channel"] == c)) for c, v in per_ch.items()),
        "drift_ok": max(drift.values()) < 0.1 if drift else False,
        "agc_ok": max(abs(v) for v in agc.values()) < 1.0,
        "buzz_ok": report["buzz_broadband_rise_db"] < 3.0 and not peaks,
    }
    verdict["go"] = all(verdict.values())
    if report["mic_silent"]:
        verdict["go"] = verdict["snr_ok"] = False
    report["verdict"] = verdict
    write_json(out_dir / "report.json", report)
    if not quiet_output:
        print(format_report(report))
    return report


def _beep_artifact(x: np.ndarray, fs: int, tones: list[int], seg: dict, tone_cfg: ToneConfig, qc_cfg: dict) -> dict:
    """Run the live motion detector over quiet probe + beeps, exactly as a session would."""
    from scipy.signal import butter, sosfilt

    from echotouch.dsp.motion import MotionMonitor

    qa, _ = seg["probe_quiet"]
    _, bb = seg["probe_beeps"]
    y = x[qa:bb]
    if tone_cfg.highpass_hz:
        y = sosfilt(butter(8, tone_cfg.highpass_hz, btype="highpass", fs=fs, output="sos"), y)
    cfg = {"frame_s": 0.01, "static_tau_s": 1.0, "on_margin_db": 10, "off_margin_db": 6, "min_on_s": 0.08,
           "hang_s": 0.15, "merge_s": 0.2, "max_event_s": 2.0, **qc_cfg}
    mon = MotionMonitor(fs, tones, cfg)
    mon.reset_static_at(qa)
    settle = int(1.5 * fs)
    mon.set_floor_span(qa + settle, seg["probe_quiet"][1])
    mon.process(y, qa)
    s, db = mon.frames()
    ba = seg["probe_beeps"][0]
    in_beeps = s >= ba
    ev = [e for e in mon.events() if e[1] > ba]
    floor = mon.floor_db if mon.floor_db is not None else float("nan")
    rise = float(db[in_beeps].max() - floor) if in_beeps.any() and mon.floor_db is not None else float("nan")
    return {"beep_artifact_db": rise, "beep_events": len(ev), "beep_ok": len(ev) == 0}


def format_report(r: dict) -> str:
    L = ["", "=== Hardware check ==="]
    cr = r["chirp_response_db"]
    chans = [k for k in cr if k != "freqs"]
    L.append("Speaker response (dB above background) at 500 Hz steps:")
    L.append("   kHz  " + "  ".join(f"{c:>6}" for c in chans))
    for i, f in enumerate(cr["freqs"]):
        L.append(f"  {f / 1000:5.1f}  " + "  ".join(f"{cr[c][i]:6.1f}" for c in chans))
    L.append("\nTone SNR (dB, 500 Hz noise bandwidth; gate ≥ 30):")
    for t in r["tones"]:
        f = t["freq"]
        s = r["tone_snr_db"][f]
        ch = "LR"[t["channel"]] if len({x["channel"] for x in r["tones"]}) == 2 else "-"
        L.append(
            f"  {f:6d} Hz  [{ch}]  SNR {s:6.1f}  {'ok' if s >= 30 else 'LOW'}   "
            f"drift {r['phase_drift_rad_per_min'][f]:.3f} rad/min   talk Δ {r['talk_level_change_db'][f]:+.2f} dB"
        )
    if "beep_events" in r:
        L.append(
            f"\nCue beeps: peak motion-energy rise {r['beep_artifact_db']:+.1f} dB, {r['beep_events']} false events "
            f"({'ok' if r['beep_ok'] else 'sessions will use visual-only cues'})"
        )
    L.append(f"\nBuzz: broadband (<15 kHz) rise {r['buzz_broadband_rise_db']:+.1f} dB (gate < 3)")
    if r["buzz_im_peaks"]:
        L.append("  intermodulation peaks: " + ", ".join(f"{p['freq']} Hz +{p['rise_db']} dB" for p in r["buzz_im_peaks"]))
    v = r["verdict"]
    L.append(
        f"\nVerdict: SNR {'ok' if v['snr_ok'] else 'FAIL'} · phase drift {'ok' if v['drift_ok'] else 'FAIL'} · "
        f"no AGC {'ok' if v['agc_ok'] else 'FAIL'} · buzz {'ok' if v['buzz_ok'] else 'FAIL'}"
    )
    L.append("GO: the tone grid is usable." if v["go"] else "NO-GO: see docs/COLLECTION.md › Hardware check for what to change.")
    L.append("Also trust your ears: if you (or anyone nearby) can hear the probe, lower the level or move the tones up.")
    L.append(f"Raw audio and report.json: {r['dir']}")
    return "\n".join(L)
