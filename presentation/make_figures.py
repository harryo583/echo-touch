"""Regenerate every figure in presentation/figures/ from the real data, runs and models.

    uv run python presentation/make_figures.py            # everything (~4 min)
    uv run python presentation/make_figures.py charts     # only charts/diagrams
    uv run python presentation/make_figures.py gui        # only GUI screenshots

Charts use one light style for slides. Colours follow a validated colour-blind-safe
categorical order (blue, orange, aqua, yellow), and every chart carries direct labels.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "presentation" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

from echotouch.collect.session import read_events, read_json  # noqa: E402
from echotouch.config import load_collect, load_gestures, load_tones  # noqa: E402
from echotouch.dataset.windows import CLASSES, SessionImager, WindowSpec, load  # noqa: E402

# ---- style ------------------------------------------------------------------------------------
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
MODEL_COL = {"gbm": S1, "cnn": S2, "ensemble": S3}
MODEL_NAME = {"gbm": "Boosted trees", "cnn": "CNN + TCN", "ensemble": "Ensemble"}
PROTO = {"random": "Random split\n(optimistic)", "cross_block": "New block,\nseen people", "lopo": "New person\n(realistic)"}
SHORT = {"tap": "Tap", "double_tap": "Double tap", "push": "Push", "pull": "Pull", "swipe_left": "Swipe left",
         "swipe_right": "Swipe right", "none": "None"}
PEOPLE_NAME = {"F-5XBF": "F-5XBF (old kit)", "F-8P97": "jacob", "F-CVQZ": "chris", "P01": "harry"}

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": SURF,
    "font.size": 12, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 12, "axes.labelsize": 12, "axes.labelcolor": INK2, "axes.edgecolor": "#bdbdbd",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "legend.frameon": False, "legend.fontsize": 11,
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
})


def save(fig, name: str) -> None:
    fig.savefig(OUT / name)
    plt.close(fig)
    print("  wrote", name, flush=True)


def latest_run() -> Path:
    return (ROOT / "runs" / "latest").resolve()


def people_order(meta) -> list[str]:
    return [p for p in ["P01", "F-CVQZ", "F-8P97", "F-5XBF"] if p in set(meta.participant)]


PCOL = {"P01": S1, "F-CVQZ": S2, "F-8P97": S3, "F-5XBF": S4}


def session_dir(contains: str) -> Path:
    return next(d for d in sorted((ROOT / "data" / "sessions").iterdir()) if contains in d.name)


# ---- diagrams -----------------------------------------------------------------------------------
def box(ax, x, y, w, h, title, sub="", fc="#f4f7fb", ec="#c9d4e2", tc=INK, fs=12):
    ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h * (0.62 if sub else 0.5), title, ha="center", va="center", fontsize=fs, weight="bold", color=tc)
    if sub:
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=fs - 3, color=INK2)


def arrow(ax, x0, y0, x1, y1, color="#8a96a3"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, mutation_scale=14))


def fig_system_overview():
    fig, ax = plt.subplots(figsize=(16, 6.2))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("EchoTouch: from inaudible tones to gestures", fontsize=18)
    row1 = [("Speakers", "8 tones, 18–21.5 kHz\nleft / right split"), ("Hand", "reflects the tones;\nmotion → Doppler shift"),
            ("Microphone", "48 kHz, one stream\nwith the speakers"), ("Demodulate", "each tone → 1 kHz\ncomplex baseband")]
    row2 = [("Motion detector", "energy vs room floor\n→ onset in ~80 ms"), ("Doppler image", "2 speakers × 64 speeds\n× 120 frames"),
            ("Ensemble", "CNN+TCN  +  boosted trees\n→ 7 class probabilities"), ("App", "act if ≥ 45 % sure;\nUI, macOS actions")]
    fc = ["#eaf2fd", "#fff1e8", "#e6f7f2", "#eaf2fd"]
    for i, (t, s) in enumerate(row1):
        box(ax, 0.4 + i * 3.95, 3.5, 3.3, 1.7, t, s, fc=fc[i % 4])
        if i:
            arrow(ax, 0.4 + i * 3.95 - 0.62, 4.35, 0.4 + i * 3.95 - 0.05, 4.35)
    for i, (t, s) in enumerate(row2):
        box(ax, 0.4 + i * 3.95, 0.7, 3.3, 1.7, t, s, fc=fc[(i + 2) % 4])
        if i:
            arrow(ax, 0.4 + i * 3.95 - 0.62, 1.55, 0.4 + i * 3.95 - 0.05, 1.55)
    ax.annotate("", xy=(2.05, 2.45), xytext=(13.5, 3.42), arrowprops=dict(arrowstyle="-|>", color="#8a96a3", lw=1.6,
                connectionstyle="arc3,rad=-0.06", mutation_scale=14))
    ax.text(8.0, 3.15, "every 10 ms", color=INK2, fontsize=10, ha="center")
    ax.text(0.4, 0.15, "Recording, training and the live app all share this pipeline (same demodulator, same images).",
            fontsize=11, color=INK2)
    save(fig, "01_system_overview.png")


def fig_session_flow():
    cfg = load_collect()["session"]
    from echotouch.collect.paced import round_minutes

    rm = round_minutes(cfg)
    steps = [("Setup\nname · questions\nsound check", 3.0, "#dfe6ee"),
             ("Part 1 · close\n5–15 cm, quiet", rm, "#bfdcf7"), ("Part 2 · mid\n15–30 cm, phone music", rm, "#9fcbf3"),
             ("Part 3 · far\n25–40 cm, room", rm, "#7fb9ef"), ("Normal use", 2.5, "#dfe6ee")]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(16, 7), gridspec_kw={"height_ratios": [1, 1.25]})
    x = 0
    for name, d, c in steps:
        ax.barh(0, d, left=x, color=c, edgecolor="white", linewidth=3, height=0.7)
        ax.text(x + d / 2, 0, name, ha="center", va="center", fontsize=10.5 if d > 2 else 9.5, color=INK)
        x += d
    ax.set_xlim(0, x)
    ax.set_yticks([])
    ax.set_xlabel("minutes")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"One self-guided session ≈ {x:.0f} min, recorded once per person")
    sets = cfg["sets"]
    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 3.2)
    ax2.text(0, 3.0, "Each part = 9 short sets, shuffled · SPACE to start · one gesture per beep (2.0–2.8 s, jittered)",
             fontsize=12, weight="bold", va="top")
    for i, st in enumerate(sets):
        col = i % 5
        row = i // 5
        cx, cy = 0.1 + col * 1.98, 1.6 - row * 1.25
        gest = "labels" in st
        box(ax2, cx, cy, 1.8, 1.0, st["title"], f"{st['reps']} beeps", fc="#e6f7f2" if gest else "#f3f3f3", fs=11)
    save(fig, "05_session_flow.png")


def fig_architecture():
    fig, ax = plt.subplots(figsize=(16, 5.2))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.set_title("CNN + TCN (93,736 parameters)", fontsize=17)
    blocks = [("Input", "2 × 64 × 120\nspeaker × speed × time", "#eef1f5"),
              ("Conv block 1", "16 ch, 3×3\nBN · GELU · pool v÷2", "#eaf2fd"),
              ("Conv block 2", "32 ch, 3×3\npool v÷2, t÷2", "#eaf2fd"),
              ("Conv block 3", "48 ch, 3×3\npool v÷2", "#eaf2fd"),
              ("Fold speed", "48 × 8 → 384\n1×1 conv → 64", "#fff1e8"),
              ("Dilated TCN", "4 residual layers\ndilation 1, 2, 4, 8", "#fff1e8"),
              ("Attention pool", "weights over time\n→ 64-d vector", "#e6f7f2"),
              ("Classifier", "dropout 0.3\nlinear → 7 classes", "#e6f7f2")]
    w = 1.75
    for i, (t, s, c) in enumerate(blocks):
        x = 0.2 + i * 1.98
        box(ax, x, 2.0, w, 2.0, t, s, fc=c, fs=11.5)
        if i:
            arrow(ax, x - 0.23, 3.0, x - 0.02, 3.0)
    ax.text(0.2, 1.25, "Shape learning", fontsize=11, color=S1, weight="bold")
    ax.text(0.2, 0.8, "Conv blocks see local Doppler shapes: a toward-burst, an away-burst, a hold.", fontsize=10.5, color=INK2)
    ax.text(8.1, 1.25, "Order and rhythm", fontsize=11, color=S2, weight="bold")
    ax.text(8.1, 0.8, "The TCN sees how shapes follow in time: tap vs double tap, push vs tap, which speaker first.",
            fontsize=10.5, color=INK2)
    ax.text(0.2, 0.3, "Input is normalised per window and speaker (median removed): volume- and laptop-invariant.",
            fontsize=10.5, color=INK2)
    save(fig, "13_architecture.png")


def fig_runtime_timeline():
    fig, ax = plt.subplots(figsize=(16, 4.6))
    ax.set_xlim(-0.55, 1.6)
    ax.set_ylim(0, 4)
    ax.set_yticks([])
    ax.set_xlabel("seconds after the hand starts moving")
    ax.grid(axis="y", visible=False)
    ax.set_title("One gesture in the live app")
    ax.axvspan(-0.45, -0.3, color="#eef1f5")
    ax.axvspan(-0.3, 0.9, color="#eaf2fd")
    ax.text(-0.375, 3.55, "static\nestimate\n(1 s before)", ha="center", va="top", fontsize=9, color=INK2)
    ax.text(-0.27, 3.85, "1.2 s window seen by the model: 0.3 s before onset + 0.9 s after", ha="left", va="top",
            fontsize=11, color=S1, weight="bold", bbox=dict(fc="#eaf2fd", ec="none", pad=2))
    ev = [(0.0, "hand starts", INK2), (0.08, "detector onset\n→ green ripple", S3), (0.96, "window complete\n+ 64 ms STFT pad", S1),
          (1.0, "classified (~5 ms)\n→ gesture shown & acted", S2)]
    for i, (t, lab, c) in enumerate(ev):
        ax.axvline(t, color=c, lw=2)
        ax.text(t + 0.015, 2.35 - (i % 2) * 0.95, lab, color=c, fontsize=11, weight="bold", va="top")
    t = np.linspace(-0.3, 0.9, 400)
    hand = np.where(t > 0, np.exp(-((t - 0.25) / 0.12) ** 2) - 0.8 * np.exp(-((t - 0.5) / 0.1) ** 2), 0)
    ax.plot(t, 0.75 + 0.45 * hand, color=INK, lw=2)
    ax.text(-0.28, 0.45, "hand velocity (sketch)", fontsize=9, color=INK2)
    save(fig, "26_runtime_timeline.png")


# ---- physics + signal --------------------------------------------------------------------------
def fig_probe_spectrum():
    import soundfile as sf

    d = session_dir("block_near_quiet_harry-1")
    ev = read_events(d / "events.jsonl")
    on = next(e["sample"] for e in ev if e["type"] == "calib_idle_start")
    x, fs = sf.read(str(d / "mic.flac"), start=on, frames=48000 * 4, dtype="float64", always_2d=True)
    x = x[:, 0]
    from scipy.signal import welch

    f, P = welch(x, fs=fs, nperseg=1 << 15)
    tx = read_json(d / "tx.json")
    fig, ax = plt.subplots(figsize=(15, 5))
    m = (f > 15500) & (f < 23000)
    ax.plot(f[m] / 1000, 10 * np.log10(P[m] + 1e-30), color=INK, lw=1)
    for t in tx["tones"]:
        c = S1 if t["channel"] == 0 else S2
        ax.axvline(t["freq"] / 1000, color=c, lw=6, alpha=0.18)
    y1 = ax.get_ylim()[1]
    ax.text(21.75, y1 - 8, "left speaker\n18 / 19 / 20 / 21 kHz", color=S1, fontsize=12, weight="bold", va="top")
    ax.text(21.75, y1 - 30, "right speaker\n18.5 / 19.5 / 20.5 / 21.5 kHz", color=S2, fontsize=12, weight="bold", va="top")
    ax.axvspan(15.5, 17.0, color="#f3f3f3")
    ax.text(15.6, ax.get_ylim()[0] + 6, "below 15 kHz is removed\nbefore saving (no speech)", fontsize=10, color=INK2)
    ax.set_xlabel("frequency (kHz)")
    ax.set_ylabel("power (dB)")
    ax.set_title("The probe as the microphone hears it (harry's MacBook, 4 s, hands still)")
    save(fig, "02_probe_spectrum.png")


def fig_doppler_physics():
    v = np.linspace(-2, 2, 200)
    fig, ax = plt.subplots(figsize=(11, 5.4))
    for f0, c in ((18000, S1), (21500, S2)):
        ax.plot(v, 2 * v * f0 / 343.0, color=c, lw=2.5)
        if f0 > 20000:
            ax.text(1.55, 2 * 1.55 * f0 / 343 + 22, f"{f0 / 1000:g} kHz tone", color=c, fontsize=12, weight="bold", ha="right")
        else:
            ax.text(-1.55, 2 * -1.55 * f0 / 343 + 30, f"{f0 / 1000:g} kHz tone", color=c, fontsize=12, weight="bold", ha="left")
    ax.axvspan(-1.0, 1.0, color="#eef6ff")
    ax.text(0, 230, "typical hand speeds\n(≈ ±1 m/s)", ha="center", fontsize=11, color=INK2)
    ax.axhline(0, color="#bdbdbd", lw=1)
    ax.set_xlabel("hand velocity toward the laptop (m/s)")
    ax.set_ylabel("Doppler shift (Hz)")
    ax.set_title("Doppler shift  Δf = 2·v·f / c   (reflection doubles it)")
    ax.text(0.15, -235, "1 m/s at 20 kHz → ≈117 Hz.\nAll tones are mapped onto one velocity axis,\nso the model sees speed, not frequency.",
            fontsize=10.5, color=INK2, va="bottom")
    save(fig, "03_doppler_physics.png")


def _monitor_frames(d: Path):
    import soundfile as sf

    from echotouch.dsp.motion import MotionMonitor

    tx = read_json(d / "tx.json")
    ev = read_events(d / "events.jsonl")
    mon = MotionMonitor(tx["fs"], [t["freq"] for t in tx["tones"]], load_collect()["qc"])
    for e in ev:
        if e["type"] == "static_reset":
            mon.reset_static_at(e["sample"])
        elif e["type"] == "floor_span":
            mon.set_floor_span(e["start"], e["end"])
    with sf.SoundFile(str(d / "mic.flac")) as f:
        n0 = 0
        while True:
            x = f.read(480000, dtype="float64", always_2d=True)
            if not len(x):
                break
            mon.process(np.ascontiguousarray(x[:, 0]), n0)
            n0 += len(x)
    return mon, ev, tx


def fig_detection_timeline():
    d = session_dir("block_near_quiet_harry-1")
    mon, ev, tx = _monitor_frames(d)
    s, db = mon.frames()
    fs = tx["fs"]
    sets = [e for e in ev if e["type"] == "set_start" and e.get("set_name") in ("swipes_lr", "push_pull")]
    a = sets[0]["sample"] + int(2.5 * fs)
    b = a + int(16 * fs)
    m = (s >= a) & (s < b)
    t = (s[m] - a) / fs
    floor = mon.floor_db
    qc = load_collect()["qc"]
    spec = WindowSpec(win_s=16.0)
    im = SessionImager(d, spec)
    img = im.image(a // 48)
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(16, 8), sharex=True, gridspec_kw={"height_ratios": [1, 1.25]})
    ax0.plot(t, db[m], color=INK, lw=1.2)
    ax0.axhline(floor, color=INK2, ls=":", lw=1)
    ax0.axhline(floor + qc["on_margin_db"], color=S2, ls="--", lw=1.2)
    ax0.axhline(floor + qc["off_margin_db"], color=S4, ls="--", lw=1.2)
    ax0.text(15.9, floor + qc["on_margin_db"] + 0.7, "start: floor + 10 dB for 80 ms", ha="right", color=S2, fontsize=10)
    ax0.text(15.9, floor + qc["off_margin_db"] - 2.4, "end: below floor + 6 dB for 150 ms", ha="right", color="#a87300", fontsize=10)
    ax0.text(15.9, floor - 2.6, "room noise floor (calibration)", ha="right", color=INK2, fontsize=10)
    for (es, ee, _) in mon.events():
        if es < b and ee > a:
            for ax in (ax0, ax1):
                ax.axvspan(max(0, (es - a) / fs), min(16, (ee - a) / fs), color=S3, alpha=0.18, lw=0)
    cues = [e for e in ev if e["type"] == "cue" and a <= e["sample"] < b]
    for c in cues:
        ax0.axvline((c["sample"] - a) / fs, color=S1, lw=1)
        ax0.text((c["sample"] - a) / fs + 0.04, ax0.get_ylim()[1] - 1, SHORT.get(c["label"], c["label"]), color=S1, fontsize=9,
                 rotation=90, va="top")
    ax0.set_ylabel("motion energy (dB)")
    ax0.set_title("Live detection on a real recording: beeps (blue), detected motion (green), Doppler image below")
    v = spec.velocity
    ax1.imshow(img[0], aspect="auto", origin="lower", extent=[0, 16, v[0], v[-1]], cmap="magma",
               vmin=np.percentile(img[0], 40), vmax=np.percentile(img[0], 99.7))
    ax1.grid(False)
    ax1.set_ylabel("left speaker\nvelocity (m/s)")
    ax1.set_xlabel("seconds")
    save(fig, "04_detection_timeline.png")


def fig_preprocessing():
    import soundfile as sf

    X, meta, spec = load(ROOT / "data" / "derived" / "windows_v1")
    row = meta[(meta.participant == "P01") & (meta.label == "push")].iloc[3]
    d = ROOT / "data" / "sessions" / row.session_id
    tx = read_json(d / "tx.json")
    fs = tx["fs"]
    st = int(row.start_sample)
    raw, _ = sf.read(str(d / "mic.flac"), start=st, frames=int(1.6 * fs), dtype="float64", always_2d=True)
    from echotouch.dataset.windows import baseband

    im = SessionImager(d, WindowSpec())
    bb0 = st // 48
    z = im.dyn[:, bb0 : bb0 + 1600]
    zfull = baseband(d / "mic.flac", fs, im.tones)[:, bb0 : bb0 + 1600]
    img = X[meta.index.get_loc(row.name)].astype(np.float32)
    t = np.arange(1600) / 1000
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.3))
    ax[0].plot(np.arange(len(raw)) / fs * 1000, raw[:, 0], color=INK, lw=0.4)
    ax[0].set_xlim(600, 606)
    ax[0].set_title("1 · microphone (6 ms)")
    ax[0].set_xlabel("ms")
    for k in range(len(im.tones)):
        ax[1].plot(t, np.abs(zfull[k]) / np.abs(zfull[k]).mean(), lw=1, color=S1 if im.channels[k] == 0 else S2, alpha=0.8)
    ax[1].set_title("2 · each tone's echo level")
    ax[1].set_xlabel("s")
    ax[1].text(0.02, 0.95, "left tones", color=S1, transform=ax[1].transAxes, va="top")
    ax[1].text(0.02, 0.86, "right tones", color=S2, transform=ax[1].transAxes, va="top")
    ax[2].plot(t, z[0].real * 1e3, color=S1, lw=1)
    ax[2].plot(t, z[0].imag * 1e3, color=S3, lw=1)
    ax[2].set_title("3 · 18 kHz baseband, static removed")
    ax[2].set_xlabel("s")
    ax[2].text(0.02, 0.95, "real", color=S1, transform=ax[2].transAxes, va="top")
    ax[2].text(0.02, 0.86, "imaginary", color=S3, transform=ax[2].transAxes, va="top")
    v = spec["v_max"]
    ax[3].imshow(img[0], aspect="auto", origin="lower", extent=[0, spec["win_s"], -v, v], cmap="magma", vmin=-62, vmax=-12)
    ax[3].grid(False)
    ax[3].set_title("4 · Doppler image (left)")
    ax[3].set_xlabel("s")
    ax[3].set_ylabel("velocity (m/s)")
    fig.suptitle("From microphone samples to the model's input: one push", x=0.01, ha="left", fontsize=15, weight="bold")
    fig.tight_layout()
    save(fig, "12_preprocessing_steps.png")


def fig_class_means():
    X, meta, spec = load(ROOT / "data" / "derived" / "windows_v1")
    v = spec["v_max"]
    fig, ax = plt.subplots(2, 7, figsize=(19, 5.8), sharex=True, sharey=True)
    for j, c in enumerate(CLASSES):
        mm = X[(meta.label == c).to_numpy()].astype(np.float32).mean(0)
        for g in (0, 1):
            ax[g, j].imshow(mm[g], aspect="auto", origin="lower", extent=[0, spec["win_s"], -v, v], cmap="magma", vmin=-60, vmax=-16)
            ax[g, j].grid(False)
        ax[0, j].set_title(SHORT[c], fontsize=13)
    ax[0, 0].set_ylabel("LEFT\nvelocity m/s")
    ax[1, 0].set_ylabel("RIGHT\nvelocity m/s")
    for a in ax[1]:
        a.set_xlabel("time (s)")
    fig.suptitle(f"Average Doppler image per class (all {len(meta):,} windows, 4 people). Up = toward the laptop",
                 x=0.01, ha="left", fontsize=15, weight="bold")
    fig.tight_layout()
    save(fig, "08_class_mean_images.png")


def fig_examples():
    X, meta, spec = load(ROOT / "data" / "derived" / "windows_v1")
    rng = np.random.default_rng(3)
    v = spec["v_max"]
    people = people_order(meta)
    fig, ax = plt.subplots(len(people), 6, figsize=(18, 2.6 * len(people)), sharex=True, sharey=True)
    for i, p in enumerate(people):
        for j, c in enumerate(CLASSES[:6]):
            idx = np.where(((meta.participant == p) & (meta.label == c) & (meta.source == "trial")).to_numpy())[0]
            k = rng.choice(idx)
            ax[i, j].imshow(X[k, 0].astype(np.float32), aspect="auto", origin="lower", extent=[0, spec["win_s"], -v, v],
                            cmap="magma", vmin=-62, vmax=-12)
            ax[i, j].grid(False)
            if i == 0:
                ax[i, j].set_title(SHORT[c])
        ax[i, 0].set_ylabel(PEOPLE_NAME.get(p, p), fontsize=11)
    fig.suptitle("Single trials (left speaker): same gesture, different people", x=0.01, ha="left", fontsize=15, weight="bold")
    fig.tight_layout()
    save(fig, "09_single_trial_examples.png")


def fig_augment():
    import torch

    from echotouch.model.cnn import augment

    X, meta, spec = load(ROOT / "data" / "derived" / "windows_v1")
    k = np.where(((meta.participant == "F-CVQZ") & (meta.label == "swipe_left")).to_numpy())[0][5]
    x = torch.tensor(X[k : k + 1].astype(np.float32))
    y = torch.tensor([4])
    swap = torch.tensor([0, 1, 2, 3, 5, 4, 6])
    of = spec["pre_s"] / spec["win_s"]

    def aug(**kw):
        g = torch.Generator().manual_seed(kw.pop("seed", 0))
        base = dict(p_swap=0.0, speed=(1.0, 1.0001), shift=0, tmask=1, vmask=1)
        base.update(kw)
        xx, yy = augment(x.clone(), y.clone(), swap, of, g, **base)
        return xx[0].numpy(), CLASSES[int(yy[0])]

    panels = [("original", X[k].astype(np.float32), "swipe_left"), ("slower (×0.8)", *aug(speed=(0.8, 0.8001))),
              ("faster (×1.25)", *aug(speed=(1.25, 1.2501))), ("time masks", *aug(tmask=30, vmask=14, seed=4)),
              ("left/right mirror", *aug(p_swap=1.0))]
    v = spec["v_max"]
    fig, ax = plt.subplots(2, 5, figsize=(18, 5.6), sharex=True, sharey=True)
    for j, (title, img, lab) in enumerate(panels):
        for g in (0, 1):
            ax[g, j].imshow(img[g], aspect="auto", origin="lower", extent=[0, spec["win_s"], -v, v], cmap="magma",
                            vmin=-62, vmax=-12)
            ax[g, j].grid(False)
        ax[0, j].set_title(f"{title}\nlabel: {SHORT[lab]}", fontsize=12)
    ax[0, 0].set_ylabel("LEFT")
    ax[1, 0].set_ylabel("RIGHT")
    fig.suptitle("Training augmentation on one swipe (new variants every batch)", x=0.01, ha="left", fontsize=15, weight="bold")
    fig.tight_layout()
    save(fig, "14_augmentations.png")


# ---- data + quality ----------------------------------------------------------------------------
def fig_dataset():
    X, meta, spec = load(ROOT / "data" / "derived" / "windows_v1")
    people = people_order(meta)
    ct = pd.crosstab(meta.participant, meta.label).reindex(index=people, columns=CLASSES)
    fig, ax = plt.subplots(figsize=(14, 5.6))
    bottom = np.zeros(len(CLASSES))
    for p in people:
        vals = ct.loc[p].to_numpy()
        ax.bar([SHORT[c] for c in CLASSES], vals, bottom=bottom, color=PCOL[p], edgecolor="white", linewidth=2, width=0.7,
               label=PEOPLE_NAME.get(p, p))
        bottom += vals
    for i, tot in enumerate(bottom):
        ax.text(i, tot + 8, f"{int(tot)}", ha="center", fontsize=11, color=INK)
    ax.set_ylabel("windows")
    ax.legend(loc="upper left", ncol=4)
    ax.set_ylim(0, bottom.max() * 1.15)
    ax.set_title(f"Dataset: {len(meta):,} windows from {len(people)} people · 6 gestures balanced, plus 'none'")
    save(fig, "06_dataset_composition.png")


def fig_reaction():
    X, meta, spec = load(ROOT / "data" / "derived" / "windows_v1")
    t = meta[(meta.source == "trial") & (meta.aligned_by == "detector") & meta.label.isin(CLASSES[:6])]
    people = people_order(meta)
    fig, ax = plt.subplots(figsize=(12, 5))
    data = [t[t.participant == p].onset_after_cue_s.clip(-0.2, 1.6).to_numpy() for p in people]
    parts = ax.violinplot(data, positions=range(len(people)), showmedians=True, widths=0.8)
    for b, p in zip(parts["bodies"], people):
        b.set_facecolor(PCOL[p])
        b.set_alpha(0.45)
    for k in ("cmedians", "cmins", "cmaxes", "cbars"):
        parts[k].set_color(INK2)
    for i, dd in enumerate(data):
        ax.text(i, np.median(dd) + 0.05, f"median {np.median(dd):.2f} s", ha="center", fontsize=10, color=INK)
    ax.set_xticks(range(len(people)), [PEOPLE_NAME.get(p, p) for p in people])
    ax.set_ylabel("motion onset after cue (s)")
    ax.set_title("Reaction time: how long after the cue the hand starts moving")
    save(fig, "07_reaction_times.png")


def fig_mute_incident():
    from echotouch.collect.verify import _tone_track

    d = session_dir("block_near_quiet_jacob-1")
    tx = read_json(d / "tx.json")
    tones = [t["freq"] for t in tx["tones"]]
    tr = _tone_track(d / "mic.flac", tx["fs"], tones)
    lvl = 20 * np.log10(np.median(tr["amp"], axis=1) + 1e-20)
    t = np.arange(len(lvl))
    fig, ax = plt.subplots(figsize=(14, 4.4))
    ax.plot(t, lvl, color=INK, lw=1.4)
    weak = [i for i in range(len(lvl)) if (tr["snr"][i] < 15).sum() >= 4 and i > 20]
    if weak:
        ax.axvspan(min(weak), max(weak) + 1, color=S2, alpha=0.18)
        ax.text(min(weak) - 6, lvl.min() + 6, "probe gone for 19 s\n(laptop muted mid-set)\n→ 5 trials excluded",
                ha="right", color="#b8501f", fontsize=11, weight="bold", va="bottom")
    ax.set_xlabel("seconds into the recording")
    ax.set_ylabel("probe level (dB)")
    ax.set_title("Why every recording is verified: a real dropout found by `verify` (jacob-1, part 1)")
    save(fig, "10_quality_mute_incident.png")


def fig_snr_by_laptop():
    rep = sorted((ROOT / "reports" / "verify").glob("verify_*.json"))[-1]
    r = json.loads(rep.read_text())
    rows = []
    for s in r["sessions"]:
        if s.get("kind") == "block" and s.get("tone_snr_db_median"):
            for f, v in s["tone_snr_db_median"].items():
                rows.append({"person": s["participant"], "tone": int(f), "snr": v})
    df = pd.DataFrame(rows).groupby(["person", "tone"]).snr.median().unstack()
    people = [p for p in ["P01", "F-CVQZ", "F-8P97", "F-5XBF"] if p in df.index]
    macs = {v["participant"]: v["machine"] for v in r["visits"].values()}
    tones = sorted(df.columns)
    fig, ax = plt.subplots(figsize=(15, 5))
    w = 0.2
    for i, p in enumerate(people):
        ax.bar(np.arange(len(tones)) + (i - 1.5) * w, df.loc[p, tones], w, color=PCOL[p], edgecolor="white", linewidth=1,
               label=f"{PEOPLE_NAME.get(p, p)} · {macs.get(p)}")
    ax.axhline(30, color=INK2, ls="--", lw=1)
    ax.text(len(tones) - 0.5, 31.5, "30 dB gate", color=INK2, ha="right", fontsize=10)
    ax.set_xticks(range(len(tones)), [f"{t / 1000:g} kHz\n{'L' if (t // 500) % 2 == 0 else 'R'}" for t in tones])
    ax.set_ylabel("median tone SNR (dB)")
    ax.legend(ncol=4, loc="upper center", fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_title("Every MacBook reproduces all 8 tones far above the gate")
    save(fig, "11_tone_snr_by_laptop.png")


# ---- results ------------------------------------------------------------------------------------
def _preds():
    run = latest_run()
    p = pd.read_csv(run / "predictions.csv")
    X, meta, spec = load(ROOT / "data" / "derived" / "windows_v1")
    p = p.merge(meta[["source", "participant", "kind", "distance"]], left_on="row", right_index=True)
    return run, p, meta


def fig_results_protocols():
    from sklearn.metrics import accuracy_score, f1_score

    run, p, meta = _preds()
    t = p[p.source == "trial"]
    fig, ax = plt.subplots(figsize=(13, 5.6))
    w = 0.26
    for i, m in enumerate(["gbm", "cnn", "ensemble"]):
        vals = []
        for pr in PROTO:
            g = t[(t.protocol == pr) & (t.model == m)]
            vals.append(f1_score(g.y_true, g.y_pred, average="macro"))
        bars = ax.bar(np.arange(3) + (i - 1) * w, vals, w, color=MODEL_COL[m], edgecolor="white", linewidth=2, label=MODEL_NAME[m])
        ax.bar_label(bars, fmt="%.2f", fontsize=11, padding=3)
    ax.axhline(1 / 7, color=INK2, ls=":", lw=1)
    ax.text(2.45, 1 / 7 + 0.015, "chance (1/7)", ha="right", color=INK2, fontsize=10)
    ax.set_xticks(range(3), list(PROTO.values()))
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("macro-F1")
    ax.legend(loc="upper right", ncol=3)
    ax.set_title(f"Three ways of testing, three models ({len(meta):,} windows, {meta.participant.nunique()} people)")
    save(fig, "15_results_by_protocol.png")


def fig_progress():
    runs = sorted((ROOT / "runs").glob("prelim_*"))
    rows = []
    for r in runs:
        s = json.loads((r / "summary.json").read_text())
        rows.append({"run": r.name, "windows": s["n_windows"], **{k: v["macro_f1"] for k, v in s["results"].items()}})
    df = pd.DataFrame(rows)
    labels = ["3 people\n1,528 windows", "3 people (+ jacob-2)\n1,919 windows", "4 people (+ harry)\n2,309 windows"][: len(df)]
    fig, ax = plt.subplots(figsize=(12, 5.6))
    for key, c, name in (("random/ensemble", S1, "Random split"), ("cross_block/ensemble", S3, "New block, seen people"),
                         ("lopo/ensemble", S2, "New person")):
        ax.plot(range(len(df)), df[key], "o-", color=c, lw=2.5, ms=9)
        dy = {"random/ensemble": 0.018, "cross_block/ensemble": -0.03, "lopo/ensemble": 0.025}[key]
        for i, v in enumerate(df[key]):
            ax.text(i, v + dy, f"{v:.2f}", ha="center", fontsize=11, color=INK, va="center")
        ly = df[key].iloc[-1] + {"random/ensemble": 0.012, "cross_block/ensemble": -0.016, "lopo/ensemble": 0}[key]
        ax.text(len(df) - 0.85, ly, name, color=c, fontsize=12, weight="bold", va="center")
    ax.set_xticks(range(len(df)), labels)
    ax.set_xlim(-0.3, len(df) - 0.1 + 0.9)
    ax.set_ylim(0.5, 1.03)
    ax.set_ylabel("macro-F1 (ensemble)")
    ax.set_title("Adding a new person moved the realistic score; more sessions from the same people didn't")
    save(fig, "16_progress_over_runs.png")


def fig_learning_curve():
    run = latest_run()
    lc = pd.read_csv(run / "learning_curve.csv")
    e = lc[lc.model == "ensemble"]
    fig, ax = plt.subplots(figsize=(12, 6))
    for p in [q for q in ["P01", "F-CVQZ", "F-8P97", "F-5XBF"] if q in set(e.test_person)]:
        g = e[e.test_person == p]
        ax.scatter(g.n_train_people + np.random.default_rng(0).uniform(-0.04, 0.04, len(g)), g.accuracy, s=40,
                   color=PCOL[p], alpha=0.5, edgecolor="white", linewidth=1, zorder=3)
        mm = g.groupby("n_train_people").accuracy.mean()
        ax.plot(mm.index, mm.values, "-", color=PCOL[p], lw=1.6)
        nudge = {"P01": 0.022, "F-CVQZ": -0.012, "F-8P97": 0.02, "F-5XBF": 0}.get(p, 0)
        ax.text(mm.index[-1] + 0.06, mm.values[-1] + nudge, PEOPLE_NAME.get(p, p), color=PCOL[p], fontsize=11, va="center", weight="bold")
    mean = e.groupby("n_train_people").accuracy.mean()
    ax.plot(mean.index, mean.values, "o-", color=INK, lw=3.5, ms=10, zorder=4)
    for k, v in mean.items():
        ax.text(k, v - 0.06, f"{v:.2f}", ha="center", fontsize=13, weight="bold")
    ax.text(mean.index[-1] + 0.06, mean.values[-1] - 0.11, "mean of\nthe people", fontsize=12, weight="bold", va="center")
    ax.axhline(1 / 7, color=INK2, ls=":", lw=1)
    ax.set_xticks(sorted(e.n_train_people.unique()))
    ax.set_xlim(0.7, e.n_train_people.max() + 0.75)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("number of people in training")
    ax.set_ylabel("accuracy on the held-out person")
    ax.set_title("Each extra person adds ~8 points for a stranger; no plateau yet")
    save(fig, "17_learning_curve.png")


def _confusion(ax, yt, yp, labels, title):
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(yt, yp, labels=labels)
    n = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(n, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), [SHORT[c] for c in labels], rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), [SHORT[c] for c in labels])
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, f"{100 * n[i, j]:.0f}", ha="center", va="center", fontsize=10,
                        color="white" if n[i, j] > 0.55 else INK)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=13)


def fig_confusions():
    run, p, meta = _preds()
    lo = p[(p.protocol == "lopo") & (p.model == "ensemble") & (p.source == "trial")]
    G = CLASSES[:6]
    g = lo[lo.y_true.isin(G)]
    gp = np.array(G)[g[[f"p_{c}" for c in G]].to_numpy().argmax(1)]
    fig, ax = plt.subplots(1, 2, figsize=(16, 7))
    _confusion(ax[0], lo.y_true, lo.y_pred, CLASSES, "New person · all 7 classes (% of each row)")
    _confusion(ax[1], g.y_true, gp, G, "New person · which gesture, given a gesture happened")
    fig.tight_layout()
    save(fig, "18_confusion_new_person.png")


def fig_per_class():
    from sklearn.metrics import f1_score

    run, p, meta = _preds()
    lo = p[(p.protocol == "lopo") & (p.source == "trial")]
    fig, ax = plt.subplots(figsize=(14, 5.4))
    w = 0.26
    for i, m in enumerate(["gbm", "cnn", "ensemble"]):
        g = lo[lo.model == m]
        f = f1_score(g.y_true, g.y_pred, labels=CLASSES, average=None)
        bars = ax.bar(np.arange(7) + (i - 1) * w, f, w, color=MODEL_COL[m], edgecolor="white", linewidth=1.5, label=MODEL_NAME[m])
        if m == "ensemble":
            ax.bar_label(bars, fmt="%.2f", fontsize=10, padding=3)
    ax.set_xticks(range(7), [SHORT[c] for c in CLASSES])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("F1 on a new person")
    ax.legend(ncol=3, loc="upper right")
    ax.set_title("Per-gesture F1 for a new person (labels: ensemble)")
    save(fig, "19_per_class_f1.png")


def fig_per_person():
    runs = sorted((ROOT / "runs").glob("prelim_*"))
    X, meta, spec = load(ROOT / "data" / "derived" / "windows_v1")
    rows = []
    for k, r in enumerate(runs):
        p = pd.read_csv(r / "predictions.csv")
        p = p[(p.protocol == "lopo") & (p.model == "ensemble")]
        p = p.rename(columns={"fold": "person"})
        for person, g in p.groupby("person"):
            rows.append({"run": k, "person": person, "acc": (g.y_true == g.y_pred).mean()})
    df = pd.DataFrame(rows)
    names = ["3 people", "3 people + jacob-2", "4 people (+ harry)"][: len(runs)]
    people = [q for q in ["F-5XBF", "F-8P97", "F-CVQZ", "P01"] if q in set(df.person)]
    fig, ax = plt.subplots(figsize=(13, 5.4))
    w = 0.26
    shades = ["#c7d9ef", "#8fb7e4", S1]
    for k in range(len(runs)):
        vals = [df[(df.run == k) & (df.person == q)].acc.mean() if ((df.run == k) & (df.person == q)).any() else np.nan for q in people]
        bars = ax.bar(np.arange(len(people)) + (k - (len(runs) - 1) / 2) * w, vals, w, color=shades[k], edgecolor="white",
                      linewidth=1.5, label=names[k])
        ax.bar_label(bars, labels=[f"{v:.2f}" if v == v else "" for v in vals], fontsize=10, padding=3)
    ax.set_xticks(range(len(people)), [PEOPLE_NAME.get(q, q) for q in people])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("accuracy when held out")
    ax.legend(ncol=3, loc="upper left")
    ax.set_title("Each person as the unseen test person, across the three dataset versions (ensemble)")
    save(fig, "20_per_person_new_person.png")


def fig_false_alarms():
    run, p, meta = _preds()
    e = p[(p.model == "ensemble") & (p.protocol == "lopo")]
    rows = []
    for kind, lab in (("idle", "stay still"), ("hover", "hand held still"), ("free", "normal laptop use"),
                      ("random", "everyday movements")):
        g = e[(e.y_true == "none") & (e.kind == kind)]
        rows.append((lab, (g.y_pred != "none").mean(), len(g)))
    g = e[(e.y_true != "none") & (e.source == "trial")]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    labels = [r[0] for r in rows] + ["MISS: gesture → none"]
    vals = [r[1] for r in rows] + [(g.y_pred == "none").mean()]
    cols = [S3, S3, S4, S2, S1]
    bars = ax.barh(labels[::-1], vals[::-1], color=cols[::-1], edgecolor="white", height=0.6)
    ax.bar_label(bars, labels=[f"{v:.0%}" for v in vals[::-1]], padding=4, fontsize=11)
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_xlabel("rate (new person)")
    ax.set_title("False alarms ('none' called a gesture) and misses, for a new person")
    save(fig, "21_false_alarms.png")


def fig_confidence():
    run, p, meta = _preds()
    fig, ax = plt.subplots(figsize=(11, 5.4))
    for proto, c in (("random", S1), ("cross_block", S3), ("lopo", S2)):
        g = p[(p.protocol == proto) & (p.model == "ensemble") & (p.source == "trial")]
        conf = g[[f"p_{k}" for k in CLASSES]].max(axis=1).to_numpy()
        ok = (g.y_true == g.y_pred).to_numpy()
        th = np.linspace(0.3, 0.95, 40)
        cov = [(conf >= t).mean() for t in th]
        acc = [ok[conf >= t].mean() if (conf >= t).any() else np.nan for t in th]
        ax.plot(cov, acc, color=c, lw=2.5)
        j = int(np.nanargmin(cov))
        ax.text(cov[j] - 0.01, acc[j] + (0.012 if proto != "cross_block" else -0.02), PROTO[proto].replace("\n", " "), color=c,
                fontsize=11, weight="bold", ha="left", va="center")
        if proto == "lopo":
            i = np.argmin(abs(th - 0.45))
            ax.plot(cov[i], acc[i], "o", color=INK, ms=9)
            ax.annotate(f"app threshold 0.45\nacts on {cov[i]:.0%}, {acc[i]:.0%} right", (cov[i], acc[i]), (cov[i] - 0.08, acc[i] - 0.1),
                        fontsize=10, arrowprops=dict(arrowstyle="-", color=INK2))
    ax.invert_xaxis()
    ax.set_xlabel("share of windows the app acts on")
    ax.set_ylabel("accuracy of those it acts on")
    ax.set_ylim(0.6, 1.01)
    ax.set_title("Confidence threshold: act less often, be right more often")
    save(fig, "22_confidence_vs_coverage.png")


def fig_training_curves():
    run = latest_run()
    h = json.loads((run / "history.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    for proto, c in (("random", S1), ("cross_block", S3), ("lopo", S2)):
        H = [v for k, v in h.items() if k.startswith(proto + "/")]
        ep = H[0]["epoch"]
        L = np.array([v["train_loss"] for v in H])
        A = np.array([v["mon_acc"] for v in H])
        ax[0].plot(ep, L.mean(0), color=c, lw=2)
        ax[1].plot(ep, A.mean(0), color=c, lw=2.2)
        ax[1].fill_between(ep, A.min(0), A.max(0), color=c, alpha=0.12)
        ax[1].text(ep[-1] + 0.5, A.mean(0)[-1] + {"random": 0.03, "cross_block": -0.03, "lopo": 0}[proto],
                   PROTO[proto].replace("\n", " "), color=c, fontsize=11, weight="bold", va="center")
    ax[0].set_title("Training loss")
    ax[0].set_xlabel("epoch")
    ax[1].set_title("Held-out accuracy during training (monitoring only)")
    ax[1].set_xlabel("epoch")
    ax[1].set_xlim(0, 58)
    ax[1].set_ylim(0, 1)
    fig.tight_layout()
    save(fig, "23_training_curves.png")


def fig_feature_importance():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.utils.class_weight import compute_sample_weight
    import yaml

    run = latest_run()
    cfg = yaml.safe_load(open(ROOT / "configs" / "train.yaml"))
    f = np.load(run / "features.npz", allow_pickle=True)
    F, names = f["F"], list(f["names"])
    X, meta, spec = load(ROOT / "data" / "derived" / "windows_v1")
    y = meta.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    imp = []
    for p in sorted(meta.participant.unique()):
        tr, te = (meta.participant != p).to_numpy(), (meta.participant == p).to_numpy()
        m = HistGradientBoostingClassifier(random_state=0, **cfg["gbm"]).fit(F[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
        imp.append(permutation_importance(m, F[te], y[te], n_repeats=4, random_state=0, scoring="f1_macro").importances_mean)
    s = pd.Series(np.mean(imp, 0), index=names).sort_values(ascending=False).head(15)[::-1]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(s.index, s.values, color=S1, edgecolor="white", height=0.65)
    ax.set_xlabel("drop in new-person macro-F1 when the feature is shuffled")
    ax.set_title("Hand-made features that carry over to new people")
    save(fig, "24_feature_importance.png")


def fig_live_vs_offline():
    run = latest_run()
    p = pd.read_csv(run / "predictions.csv")
    p = p[(p.protocol == "lopo") & (p.model == "ensemble")]
    off = p.groupby("fold").apply(lambda g: (g.y_true == g.y_pred).mean(), include_groups=False)
    live = {r["person"]: r["accuracy"] for r in json.loads(((ROOT / "models" / "latest") / "model.json").read_text())["evaluation"]["lopo_per_person"]}
    people = [q for q in ["F-5XBF", "F-8P97", "F-CVQZ", "P01"] if q in live]
    fig, ax = plt.subplots(figsize=(12, 5))
    w = 0.36
    b1 = ax.bar(np.arange(len(people)) - w / 2, [off[q] for q in people], w, color="#c7d9ef", edgecolor="white",
                label="evaluated model · 1.6 s, centred static · result ≈1.9 s after onset")
    b2 = ax.bar(np.arange(len(people)) + w / 2, [live[q] for q in people], w, color=S1, edgecolor="white",
                label="live model · 1.2 s, causal static · result ≈0.95 s after onset")
    ax.bar_label(b1, fmt="%.2f", padding=3, fontsize=10)
    ax.bar_label(b2, fmt="%.2f", padding=3, fontsize=10)
    ax.set_xticks(range(len(people)), [PEOPLE_NAME.get(q, q) for q in people])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("new-person accuracy")
    ax.legend(loc="upper left", fontsize=10)
    mo, ml = np.mean([off[q] for q in people]), np.mean([live[q] for q in people])
    ax.set_title(f"The live model answers twice as fast at the same accuracy (mean {mo:.2f} vs {ml:.2f})")
    save(fig, "25_live_vs_offline.png")


# ---- GUI screenshots (replaying a real recording through the live engine) ----------------------
def gui():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import soundfile as sf
    from PyQt6.QtWidgets import QApplication

    from echotouch.runtime.classifier import Classifier
    from echotouch.runtime.engine import Engine
    from echotouch.runtime.ui import Stage

    app = QApplication.instance() or QApplication([])
    W, H = 1600, 1000

    def pump(sec):
        t0 = time.monotonic()
        while time.monotonic() - t0 < sec:
            app.processEvents()
            time.sleep(0.004)

    clf = Classifier(ROOT / "models" / "latest")
    eng = Engine(clf, load_tones(), load_collect(), sim=True, calib_s=1.0)   # sim: no real audio device
    st = Stage(eng, system_actions=False, windowed=True)
    st.resize(W, H)
    st.show()
    pump(0.5)
    st.grab().save(str(OUT / "gui_01_calibrating.png"))
    print("  wrote gui_01_calibrating.png", flush=True)

    # Feed harry's real recording into the engine at real-time speed (instead of the microphone).
    d = session_dir("block_near_quiet_harry-1")
    ev = read_events(d / "events.jsonl")
    a = next(e for e in ev if e["type"] == "calib_idle_start")["sample"]
    b = next(e for e in ev if e["type"] == "calib_idle_end")["sample"]
    rst = next(e for e in ev if e["type"] == "static_reset")["sample"]
    eng.monitor.reset_static_at(rst)
    eng.monitor.set_floor_span(a, b)
    eng.status = "ready"
    eng.events.put({"type": "ready"})
    eng._running = True
    import threading

    threading.Thread(target=eng._infer_loop, daemon=True).start()
    sets = [e for e in ev if e["type"] == "set_start"]
    x, fs = sf.read(str(d / "mic.flac"), dtype="float32", always_2d=True)
    x = x[:, 0]
    playing = {"on": True}

    # Fast-forward through calibration silently, then play in real time from a swipe set.
    target = next(e["sample"] for e in sets if e.get("set_name") in ("swipes_lr", "swipes_rl")) - fs
    n = 0
    while n + 480 <= target:
        eng._consume(x[n : n + 480], n)
        n += 480
    while not eng.events.empty():
        eng.events.get()
    eng._last_onset = n

    def feeder_rt(start):
        k = start
        t0 = time.monotonic()
        while playing["on"] and k + 480 <= len(x):
            eng._consume(x[k : k + 480], k)
            k += 480
            lag = t0 + (k - start) / fs - time.monotonic()
            if lag > 0:
                time.sleep(lag)

    th = threading.Thread(target=feeder_rt, args=(n,), daemon=True)
    th.start()
    st.mode = "deck"
    shots = {"gui_02_deck_live_gesture.png": None}
    t0 = time.monotonic()
    got = False
    while time.monotonic() - t0 < 25:
        pump(0.05)
        if st.toasts and st.toasts[-1].sub and "%" in st.toasts[-1].sub and not got and time.monotonic() - st.toasts[-1].t0 > 0.25:
            st.grab().save(str(OUT / "gui_02_deck_live_gesture.png"))
            print("  wrote gui_02_deck_live_gesture.png  (", st.toasts[-1].sub, ")", flush=True)
            got = True
            break
    pump(1.5)
    # Card tour (gestures by key; the sonar strip keeps showing the real recording).
    st.threshold = 1.01  # stop live predictions from moving the UI during the tour

    def go_to(key):
        from echotouch.runtime.ui import CARDS

        st.idx = [c.key for c in CARDS].index(key)
        pump(0.9)

    go_to("sonar")
    st.handle("push", 1.0, source="key")
    pump(3.0)
    st.grab().save(str(OUT / "gui_03_sonar_open.png"))
    print("  wrote gui_03_sonar_open.png", flush=True)
    st.handle("double_tap", 1.0, source="key")
    pump(0.8)
    go_to("photos")
    st.grab().save(str(OUT / "gui_04_photos_card.png"))
    print("  wrote gui_04_photos_card.png", flush=True)
    st.handle("push", 1.0, source="key")
    pump(3.5)
    st.grab().save(str(OUT / "gui_05_photos_open.png"))
    print("  wrote gui_05_photos_open.png", flush=True)
    st.handle("double_tap", 1.0, source="key")
    pump(0.8)
    go_to("music")
    st.handle("push", 1.0, source="key")
    pump(1.0)
    st.handle("push", 1.0, source="key")
    pump(0.35)
    st.grab().save(str(OUT / "gui_06_music_open.png"))
    print("  wrote gui_06_music_open.png", flush=True)
    st.handle("double_tap", 1.0, source="key")
    pump(0.8)
    go_to("guide")
    st.handle("push", 1.0, source="key")
    pump(1.0)
    st.grab().save(str(OUT / "gui_07_guide.png"))
    print("  wrote gui_07_guide.png", flush=True)
    st.handle("double_tap", 1.0, source="key")
    pump(0.8)
    go_to("desktop")
    st.handle("push", 1.0, source="key")
    pump(0.8)
    st.handle("swipe_left", 1.0, source="key")
    pump(0.4)
    st.hud.grab().save(str(OUT / "gui_08_desktop_mode_panel.png"))
    print("  wrote gui_08_desktop_mode_panel.png", flush=True)
    playing["on"] = False
    eng._running = False
    eng._jobs.put(None)

    # Recording app screens (the friends' kit).
    from echotouch.collect.paced import RoundWindow, set_trials
    from echotouch.collect.block import BlockSession
    from echotouch.collect.session import DataStore
    from echotouch.collect.wizard import SessionContext, Wizard
    import tempfile

    tmp = Path(tempfile.mkdtemp())
    cfg = load_collect()
    store = DataStore(tmp)
    ctx = SessionContext(store=store, collect_cfg=cfg, gestures_cfg=load_gestures(), tone_cfg=load_tones(), sim=True)
    wz = Wizard(ctx)
    wz.resize(W, H)
    wz.show()
    pump(0.4)
    wz.grab().save(str(OUT / "rec_01_welcome.png"))
    wz._press("space")
    pump(0.3)
    wz.tag_edit.setText("harry-1")
    pump(0.2)
    wz.grab().save(str(OUT / "rec_02_session_name.png"))
    wz._submit_tag()
    pump(0.2)
    wz._press("r")
    pump(0.2)
    wz._press("1")
    pump(0.2)
    wz._press("d")
    pump(0.3)
    wz.grab().save(str(OUT / "rec_03_checklist.png"))
    wz._how_it_works()
    pump(0.3)
    wz.grab().save(str(OUT / "rec_04_how_it_works.png"))
    print("  wrote rec_01…04", flush=True)
    sc = cfg["session"]
    store.add_participant("right", False, pid="F-DEMO")
    blk = BlockSession(store=store, kind="block", participant="F-DEMO", room="x", tone_cfg=load_tones(), collect_cfg=cfg,
                       trials=[], timing=cfg["timing"], condition="near_quiet", cond_cfg=sc["rounds"]["near_quiet"], sim=True)
    sets_cfg = [s for s in sc["sets"] if s["id"] in ("swipes_lr", "push_pull", "random")]
    rw = RoundWindow(blk, sets_cfg, load_gestures(), sc["cue"], sc["rounds"]["near_quiet"], 1,
                     "EchoTouch  ·  harry-1  ·  step 2 of 5  ·  about 20 min left", np.random.default_rng(0))
    rw.resize(W, H)
    rw.show()
    pump(0.3)
    rw.grab().save(str(OUT / "rec_05_part_intro.png"))
    rw.phase = "ready"
    rw._ready()
    pump(0.3)
    rw.grab().save(str(OUT / "rec_06_set_ready.png"))
    from echotouch.collect.ui import GO

    t = set_trials(sets_cfg[0], load_gestures(), np.random.default_rng(0), "x")[1]
    rw._show(t["cue_text"], "", "", count="2 / 16", footer="ESC  stop", color=GO, size=72)
    pump(0.2)
    rw.grab().save(str(OUT / "rec_07_beep_cue.png"))
    rw._show("Hmm…", "Only 9 of 16 were picked up. Try gesturing a bit closer and a bit bigger,\nstarting right after each beep.",
             "", footer="R  redo this set    ·    SPACE  continue anyway", color="#ffb347", size=60)
    pump(0.2)
    rw.grab().save(str(OUT / "rec_08_set_feedback.png"))
    print("  wrote rec_05…08", flush=True)


CHARTS = [fig_system_overview, fig_probe_spectrum, fig_doppler_physics, fig_detection_timeline, fig_session_flow,
          fig_dataset, fig_reaction, fig_class_means, fig_examples, fig_mute_incident, fig_snr_by_laptop,
          fig_preprocessing, fig_architecture, fig_augment, fig_results_protocols, fig_progress, fig_learning_curve,
          fig_confusions, fig_per_class, fig_per_person, fig_false_alarms, fig_confidence, fig_training_curves,
          fig_feature_importance, fig_live_vs_offline, fig_runtime_timeline]

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "charts"):
        for f in CHARTS:
            try:
                f()
            except Exception as e:  # noqa: BLE001
                print(f"  FAILED {f.__name__}: {e!r}", flush=True)
    if what in ("all", "gui"):
        gui()
