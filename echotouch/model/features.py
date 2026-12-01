"""Hand-crafted features from a Doppler image, for the gradient-boosted baseline (PLAN.md §9, M1).

Each image is [2 speakers, n_v velocity bins, n_t frames] in dB relative to the static echo.
Features describe *how much* motion, *which direction* (sign of velocity), *when* (8 time bins),
*how many bursts*, and *left/right timing* (swipes). About 70 numbers per window.
"""

from __future__ import annotations

import numpy as np

STATIC_V = 0.15  # |v| below this is the residual static line; ignored


def _bursts(e: np.ndarray, thr: float) -> int:
    above = e > thr
    return int(np.sum(above[1:] & ~above[:-1]) + above[0])


def features(img: np.ndarray, velocity: np.ndarray, frame_s: float = 0.01, n_tbins: int = 8) -> tuple[np.ndarray, list[str]]:
    P = 10 ** (img.astype(np.float64) / 10)
    pos = velocity > STATIC_V
    neg = velocity < -STATIC_V
    mov = pos | neg
    vals, names = [], []

    def add(name, v):
        names.append(name)
        vals.append(float(v))

    envs, cents = [], []
    for g, ch in enumerate("LR"):
        p = P[g]
        e = p[mov].sum(axis=0)
        ep, en = p[pos].sum(axis=0), p[neg].sum(axis=0)
        cent = (velocity[mov, None] * p[mov]).sum(axis=0) / (e + 1e-12)
        spread = np.sqrt(((velocity[mov, None] - cent) ** 2 * p[mov]).sum(axis=0) / (e + 1e-12))
        floor = np.median(e)
        act = e > floor * 3
        w = np.clip(e - floor, 0, None)
        envs.append(e)
        cents.append(cent)
        add(f"{ch}_log_energy", np.log10(e.sum() + 1e-12))
        add(f"{ch}_log_peak", np.log10(e.max() + 1e-12))
        add(f"{ch}_peak_time", np.argmax(e) * frame_s)
        add(f"{ch}_active_s", act.sum() * frame_s)
        add(f"{ch}_bursts", _bursts(e, floor + 0.5 * (e.max() - floor)))
        add(f"{ch}_pos_neg_ratio", np.log10((ep.sum() + 1e-12) / (en.sum() + 1e-12)))
        add(f"{ch}_cent_mean", (cent * w).sum() / (w.sum() + 1e-12))
        add(f"{ch}_cent_max", cent[act].max() if act.any() else 0.0)
        add(f"{ch}_cent_min", cent[act].min() if act.any() else 0.0)
        add(f"{ch}_spread_mean", (spread * w).sum() / (w.sum() + 1e-12))
        add(f"{ch}_displacement", (cent * act).sum() * frame_s)
        # Velocity extent: highest |v| bin carrying ≥ 10% of the peak column power.
        col = p[:, np.argmax(e)]
        strong = velocity[col > 0.1 * col[mov].max()] if col[mov].max() > 0 else np.array([0.0])
        add(f"{ch}_vmax", strong.max())
        add(f"{ch}_vmin", strong.min())
        # Temporal profile: toward / away energy in time bins (normalised by the window total).
        tot = e.sum() + 1e-12
        for b, idx in enumerate(np.array_split(np.arange(p.shape[1]), n_tbins)):
            add(f"{ch}_pos_t{b}", ep[idx].sum() / tot)
            add(f"{ch}_neg_t{b}", en[idx].sum() / tot)
    # Left/right relations (swipes): energy balance, timing lag, centroid agreement.
    eL, eR = envs
    add("LR_log_energy_ratio", np.log10((eL.sum() + 1e-12) / (eR.sum() + 1e-12)))
    a, b = eL - eL.mean(), eR - eR.mean()
    xc = np.correlate(a, b, mode="full")
    lag = (np.argmax(xc) - (len(a) - 1)) * frame_s
    add("LR_lag_s", lag)
    add("LR_xcorr", xc.max() / (np.sqrt((a**2).sum() * (b**2).sum()) + 1e-12))
    add("LR_peak_time_diff", (np.argmax(eL) - np.argmax(eR)) * frame_s)
    cL, cR = cents
    add("LR_cent_diff", np.average(cL - cR, weights=eL + eR + 1e-12))
    add("LR_cent_corr", np.corrcoef(cL, cR)[0, 1] if np.std(cL) > 0 and np.std(cR) > 0 else 0.0)
    return np.nan_to_num(np.array(vals)), names


def feature_matrix(X: np.ndarray, velocity: np.ndarray) -> tuple[np.ndarray, list[str]]:
    rows = []
    names: list[str] = []
    for img in X:
        f, names = features(img, velocity)
        rows.append(f)
    return np.stack(rows), names
