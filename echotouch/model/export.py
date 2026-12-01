"""Train and save the deployable model: `python -m echotouch.model.export [--eval]`.

The runtime cannot use the evaluated windows as-is (their static removal looks 0.5 s into the
future). The deployed model uses RUNTIME_SPEC instead:
  * causal static removal: the static echo is the mean of the 1 s *before* the window
  * a 1.2 s window (0.3 s before onset + 0.9 s after), so a gesture is recognised ~0.95 s after it starts

Steps: build the runtime window cache (incremental) → optionally re-run leave-one-person-out for
this exact configuration (--eval) → train the boosted trees + CNN on all data → save to
models/<name>/ and point models/latest at it.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

from echotouch.config import ROOT, data_root, load_collect
from echotouch.dataset.windows import WindowSpec, build, load
from echotouch.model.cnn import n_params, predict_proba, train_model
from echotouch.model.features import feature_matrix

RUNTIME_SPEC = WindowSpec(win_s=1.2, pre_s=0.3, static_mode="pre")
CACHE = "windows_rt_v1"


def _swap_map(classes):
    m = np.arange(len(classes))
    a, b = classes.index("swipe_left"), classes.index("swipe_right")
    m[a], m[b] = b, a
    return m


def fit_ensemble(X, F, y, classes, cfg, seed=0):
    spec_onset = RUNTIME_SPEC.pre_s / RUNTIME_SPEC.win_s
    gbm = HistGradientBoostingClassifier(random_state=seed, **cfg["gbm"])
    gbm.fit(F, y, sample_weight=compute_sample_weight("balanced", y))
    cnn, hist = train_model(X, y, len(classes), cfg["cnn"], _swap_map(classes), spec_onset, seed=seed)
    return gbm, cnn, hist


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true", help="also run leave-one-person-out for the runtime configuration")
    ap.add_argument("--name", help="model folder name (default: echotouch_rt_<date>)")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(ROOT / "configs" / "train.yaml"))
    classes = cfg["classes"]
    t0 = time.time()

    cache = build(data_root(), load_collect(), spec=RUNTIME_SPEC, out=data_root() / "derived" / CACHE)
    X, meta, spec = load(cache)
    X = X.astype(np.float32)
    y = meta["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    F, fnames = feature_matrix(X, RUNTIME_SPEC.velocity)
    print(f"{len(meta)} windows {X.shape}, {F.shape[1]} features", flush=True)

    evaluation = None
    if args.eval:
        rows = []
        for p in sorted(meta["participant"].unique()):
            te = (meta["participant"] == p).to_numpy() & (meta["source"] == "trial").to_numpy()
            tr = (meta["participant"] != p).to_numpy()
            gbm, cnn, _ = fit_ensemble(X[tr], F[tr], y[tr], classes, cfg)
            P = (gbm.predict_proba(F[te]) + predict_proba(cnn, X[te])) / 2
            rows.append({"person": p, "n": int(te.sum()), "accuracy": accuracy_score(y[te], P.argmax(1)),
                         "macro_f1": f1_score(y[te], P.argmax(1), average="macro")})
            print(f"  new person {p}: acc {rows[-1]['accuracy']:.3f}  macro-F1 {rows[-1]['macro_f1']:.3f}", flush=True)
        yt = np.concatenate([y[(meta.participant == r["person"]).to_numpy() & (meta.source == "trial").to_numpy()] for r in rows])
        evaluation = {"lopo_per_person": rows,
                      "lopo_accuracy_mean": float(np.mean([r["accuracy"] for r in rows])),
                      "lopo_macro_f1_mean": float(np.mean([r["macro_f1"] for r in rows])), "n": int(len(yt))}

    print("training final models on all data…", flush=True)
    gbm, cnn, hist = fit_ensemble(X, F, y, classes, cfg)
    name = args.name or f"echotouch_rt_{datetime.now().strftime('%Y%m%d-%H%M')}"
    out = ROOT / "models" / name
    out.mkdir(parents=True, exist_ok=True)
    torch.save(cnn.cpu().state_dict(), out / "cnn.pt")
    with open(out / "gbm.pkl", "wb") as f:
        pickle.dump(gbm, f)
    info = {
        "name": name, "created": datetime.now().isoformat(timespec="seconds"), "classes": classes,
        "spec": asdict(RUNTIME_SPEC), "cnn": {**cfg["cnn"], "params": n_params(cnn)}, "gbm": cfg["gbm"],
        "features": fnames, "train_windows": int(len(meta)),
        "train_people": sorted(meta["participant"].unique().tolist()),
        "train_final_acc": float(hist["train_acc"][-1]), "evaluation": evaluation,
    }
    (out / "model.json").write_text(json.dumps(info, indent=2))
    latest = ROOT / "models" / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(name)
    print(f"saved {out} in {(time.time() - t0) / 60:.1f} min", flush=True)
    return out


if __name__ == "__main__":
    main()
