"""CNN + dilated TCN classifier over Doppler images (PLAN.md §9, M2), with augmentation.

  input 2 × 64 × 160 (speaker × velocity × time)
  → 3 conv blocks (16, 32, 48 ch), pooling mostly along velocity  → 48 × 8 × 80
  → velocity folded into channels → 1×1 conv to 64
  → 4 residual dilated temporal conv layers (dilation 1, 2, 4, 8)
  → attention pooling over time → dropout → linear (n classes)
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def normalise(x: torch.Tensor) -> torch.Tensor:
    """Per-window, per-speaker: subtract the median level (gain/volume invariance), scale ~unit."""
    med = x.flatten(2).median(dim=2).values[:, :, None, None]
    return (x - med) / 10.0


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, pool):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.pool = nn.MaxPool2d(pool)

    def forward(self, x):
        return self.pool(F.gelu(self.bn(self.conv(x))))


class TemporalBlock(nn.Module):
    def __init__(self, ch, dilation, p_drop):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(p_drop)

    def forward(self, x):
        return x + self.drop(F.gelu(self.bn(self.conv(x))))


class DopplerNet(nn.Module):
    def __init__(self, n_classes: int, n_v: int = 64, width: int = 64, p_drop: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBlock(2, 16, (2, 1)),   # 64 → 32 velocity
            ConvBlock(16, 32, (2, 2)),  # 32 → 16, 160 → 80 time
            ConvBlock(32, 48, (2, 1)),  # 16 → 8
        )
        self.proj = nn.Conv1d(48 * (n_v // 8), width, 1)
        self.tcn = nn.Sequential(*[TemporalBlock(width, d, 0.1) for d in (1, 2, 4, 8)])
        self.att = nn.Conv1d(width, 1, 1)
        self.drop = nn.Dropout(p_drop)
        self.head = nn.Linear(width, n_classes)

    def forward(self, x):
        h = self.stem(normalise(x))           # B, 48, 8, 80
        h = h.flatten(1, 2)                   # B, 384, 80
        h = self.tcn(F.gelu(self.proj(h)))    # B, 64, 80
        a = torch.softmax(self.att(h), dim=-1)
        z = (h * a).sum(-1)
        return self.head(self.drop(z))


# ---- augmentation (on the device, per batch) --------------------------------------------------
def augment(x: torch.Tensor, y: torch.Tensor, swap_map: torch.Tensor | None, onset_frac: float,
            rng: torch.Generator, p_swap=0.5, speed=(0.8, 1.25), shift=15, tmask=12, vmask=6):
    B, C, V, T = x.shape
    dev = x.device
    # Speed perturbation: a faster gesture is shorter in time AND higher in velocity.
    s = torch.exp(torch.empty(B, device="cpu").uniform_(math.log(speed[0]), math.log(speed[1]), generator=rng)).to(dev)
    x0 = 2 * onset_frac - 1  # time anchor (normalised coords) = the motion onset
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = s                    # time (W): x_in = x0 + (x_out - x0) * s
    theta[:, 0, 2] = x0 * (1 - s)
    theta[:, 1, 1] = 1 / s                # velocity (H): v_in = v_out / s
    grid = F.affine_grid(theta, (B, C, V, T), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    # Time shift.
    k = int(torch.randint(-shift, shift + 1, (1,), generator=rng))
    if k:
        x = torch.roll(x, k, dims=3)
    # Masks (set to the window's median level).
    med = x.flatten(2).median(dim=2).values[:, :, None, None]
    t0 = torch.randint(0, T - tmask, (B,), generator=rng)
    v0 = torch.randint(0, V - vmask, (B,), generator=rng)
    tl = torch.randint(0, tmask + 1, (B,), generator=rng)
    vl = torch.randint(0, vmask + 1, (B,), generator=rng)
    ti = torch.arange(T)[None, :]
    vi = torch.arange(V)[None, :]
    mt = ((ti >= t0[:, None]) & (ti < (t0 + tl)[:, None])).to(dev)[:, None, None, :]
    mv = ((vi >= v0[:, None]) & (vi < (v0 + vl)[:, None])).to(dev)[:, None, :, None]
    x = torch.where(mt | mv, med.expand_as(x), x)
    # Left/right mirror: swap speakers and relabel swipe_left ↔ swipe_right.
    if swap_map is not None:
        sw = (torch.rand(B, generator=rng) < p_swap).to(dev)
        x = torch.where(sw[:, None, None, None], x.flip(1), x)
        y = torch.where(sw, swap_map[y], y)
    return x, y


def train_model(X_tr: np.ndarray, y_tr: np.ndarray, n_classes: int, cfg: dict, swap_map: np.ndarray | None,
                onset_frac: float, X_mon=None, y_mon=None, seed: int = 0, device: str | None = None):
    """Train one model. Returns (model, history). X_mon/y_mon are only *monitored* (curves), never used to select."""
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = DopplerNet(n_classes, n_v=X_tr.shape[2], width=cfg["width"], p_drop=cfg["dropout"]).to(dev)
    counts = np.bincount(y_tr, minlength=n_classes).astype(float)
    w = torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), dtype=torch.float32, device=dev)
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=cfg["label_smoothing"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    epochs = cfg["epochs"]
    steps = epochs * math.ceil(len(X_tr) / cfg["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    Xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    smap = torch.tensor(swap_map, device=dev) if swap_map is not None else None
    hist = {"epoch": [], "train_loss": [], "train_acc": [], "mon_acc": []}
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=rng)
        tot, correct, n = 0.0, 0, 0
        for i in range(0, len(perm), cfg["batch"]):
            idx = perm[i : i + cfg["batch"]]
            xb, yb = Xt[idx].to(dev), yt[idx].to(dev)
            if cfg.get("augment", True):
                xb, yb = augment(xb, yb, smap, onset_frac, rng)
            out = model(xb)
            loss = lossf(out, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
            correct += int((out.argmax(1) == yb).sum())
            n += len(idx)
        hist["epoch"].append(ep + 1)
        hist["train_loss"].append(tot / n)
        hist["train_acc"].append(correct / n)
        if X_mon is not None and len(X_mon):
            p = predict_proba(model, X_mon, dev)
            hist["mon_acc"].append(float((p.argmax(1) == y_mon).mean()))
    return model, hist


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, device=None, batch: int = 256) -> np.ndarray:
    dev = device or next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.tensor(X[i : i + batch], dtype=torch.float32, device=dev)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
