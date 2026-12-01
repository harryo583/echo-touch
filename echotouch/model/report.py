"""Metrics and plotting helpers for the results notebook (notebooks/01_preliminary_model.ipynb)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

PROTOCOLS = {
    "random": "Random split\n(optimistic)",
    "cross_block": "New block,\nseen people",
    "lopo": "New person\n(realistic)",
}
MODELS = {"gbm": "Boosted trees", "cnn": "CNN + TCN", "ensemble": "Ensemble"}
MODEL_COLORS = {"gbm": "#4C78A8", "cnn": "#F58518", "ensemble": "#54A24B"}
PERSON_COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D"]


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "legend.frameon": False,
    })


def load_run(run_dir: Path):
    run_dir = Path(run_dir).resolve()
    preds = pd.read_csv(run_dir / "predictions.csv")
    summary = json.loads((run_dir / "summary.json").read_text())
    history = json.loads((run_dir / "history.json").read_text())
    feats = np.load(run_dir / "features.npz", allow_pickle=True)
    return run_dir, preds, summary, history, feats


def attach_meta(preds: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    cols = ["source", "participant", "session_id", "condition", "distance", "kind", "design", "prompt", "session_tag"]
    return preds.merge(meta[cols], left_on="row", right_index=True)


def metrics(df: pd.DataFrame) -> dict:
    return {
        "accuracy": accuracy_score(df.y_true, df.y_pred),
        "balanced_acc": balanced_accuracy_score(df.y_true, df.y_pred),
        "macro_f1": f1_score(df.y_true, df.y_pred, average="macro"),
        "n": len(df),
    }


def metrics_table(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (proto, model), g in p.groupby(["protocol", "model"]):
        rows.append({"protocol": proto, "model": model, **metrics(g)})
    t = pd.DataFrame(rows)
    t["protocol"] = pd.Categorical(t["protocol"], list(PROTOCOLS))
    t["model"] = pd.Categorical(t["model"], list(MODELS))
    return t.sort_values(["protocol", "model"]).reset_index(drop=True)


def per_class_f1(p: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    rows = []
    for (proto, model), g in p.groupby(["protocol", "model"]):
        f = f1_score(g.y_true, g.y_pred, labels=classes, average=None, zero_division=0)
        rows += [{"protocol": proto, "model": model, "class": c, "f1": v} for c, v in zip(classes, f)]
    return pd.DataFrame(rows)


def plot_confusion(ax, g: pd.DataFrame, classes: list[str], title: str, short: dict | None = None) -> None:
    cm = confusion_matrix(g.y_true, g.y_pred, labels=classes)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    labels = [short.get(c, c) if short else c for c in classes]
    ax.set_xticks(range(len(classes)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.grid(False)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, f"{100 * norm[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.55 else "#333")
    ax.set_title(f"{title}\nacc {accuracy_score(g.y_true, g.y_pred):.2f} · macro-F1 "
                 f"{f1_score(g.y_true, g.y_pred, average='macro'):.2f}", fontsize=9)
