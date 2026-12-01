"""Train and evaluate the preliminary models: `python -m echotouch.model.run [--quick]`.

Writes runs/<timestamp>/:
  predictions.csv   one row per (protocol, model, fold, window): true label, prediction, class probabilities
  history.json      CNN training curves per (protocol, fold)
  summary.json      accuracy / macro-F1 per protocol × model, dataset counts, settings
  features.npz      hand-crafted feature matrix + names (for the notebook)
and updates runs/latest → that folder.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from echotouch.config import ROOT
from echotouch.dataset.windows import load
from echotouch.model.cnn import n_params, predict_proba, train_model, DopplerNet
from echotouch.model.features import feature_matrix


def folds(meta: pd.DataFrame, protocol: str, y: np.ndarray, cfg: dict):
    """Yield (fold_name, train_idx, test_idx)."""
    n = len(meta)
    is_trial = (meta["source"] == "trial").to_numpy()
    if protocol == "random":
        skf = StratifiedKFold(cfg["random_folds"], shuffle=True, random_state=cfg["seed"])
        for k, (tr, te) in enumerate(skf.split(np.zeros(n), y)):
            yield f"fold{k}", tr, te
    elif protocol == "cross_block":
        # Test = one recorded block (a part of a session); free-use windows always stay in training.
        for sid in sorted(meta.loc[is_trial, "session_id"].unique()):
            te = np.where((meta["session_id"] == sid).to_numpy())[0]
            tr = np.setdiff1d(np.arange(n), te)
            yield sid, tr, te
    elif protocol == "lopo":
        for p in sorted(meta["participant"].unique()):
            te = np.where((meta["participant"] == p).to_numpy())[0]
            tr = np.where((meta["participant"] != p).to_numpy())[0]
            yield p, tr, te
    else:
        raise ValueError(protocol)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "train.yaml"))
    ap.add_argument("--quick", action="store_true", help="few epochs, 2 folds per protocol (smoke test)")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    X, meta, spec = load(ROOT / cfg["cache"])
    classes = cfg["classes"]
    y = meta["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    velocity = np.linspace(-spec["v_max"], spec["v_max"], spec["n_v"])
    onset_frac = spec["pre_s"] / spec["win_s"]
    swap_map = np.arange(len(classes))
    swap_map[classes.index("swipe_left")], swap_map[classes.index("swipe_right")] = (
        classes.index("swipe_right"), classes.index("swipe_left"))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(args.out or ROOT / "runs" / f"prelim_{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(meta)} windows, classes {classes} → {out}", flush=True)

    t0 = time.time()
    F, fnames = feature_matrix(X.astype(np.float32), velocity)
    np.savez_compressed(out / "features.npz", F=F, names=np.array(fnames))
    print(f"features {F.shape} in {time.time() - t0:.0f}s", flush=True)

    Xf = X.astype(np.float32)
    cnn_cfg = dict(cfg["cnn"])
    if args.quick:
        cnn_cfg["epochs"] = 3
    preds, hist_all = [], {}
    for protocol in cfg["protocols"]:
        fl = list(folds(meta, protocol, y, cfg))
        if args.quick:
            fl = fl[:2]
        for fold, tr, te in fl:
            t1 = time.time()
            base = {"protocol": protocol, "fold": fold}
            # Gradient-boosted trees on hand-made features.
            gbm = HistGradientBoostingClassifier(random_state=cfg["seed"], **cfg["gbm"])
            gbm.fit(F[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
            pg = gbm.predict_proba(F[te])
            # CNN + TCN on the Doppler images.
            model, hist = train_model(Xf[tr], y[tr], len(classes), cnn_cfg, swap_map, onset_frac,
                                      X_mon=Xf[te], y_mon=y[te], seed=cfg["seed"])
            pc = predict_proba(model, Xf[te])
            hist_all[f"{protocol}/{fold}"] = hist
            for name, P in (("gbm", pg), ("cnn", pc), ("ensemble", (pg + pc) / 2)):
                for j, i in enumerate(te):
                    preds.append({**base, "model": name, "row": int(i), "y_true": classes[y[i]],
                                  "y_pred": classes[int(P[j].argmax())],
                                  **{f"p_{c}": round(float(P[j, k]), 5) for k, c in enumerate(classes)}})
            accs = {n_: accuracy_score(y[te], P_.argmax(1)) for n_, P_ in (("gbm", pg), ("cnn", pc), ("ens", (pg + pc) / 2))}
            print(f"  {protocol:11} {fold:55} n={len(te):4}  " + "  ".join(f"{k} {v:.3f}" for k, v in accs.items())
                  + f"  ({time.time() - t1:.0f}s)", flush=True)

    pdf = pd.DataFrame(preds)
    pdf.to_csv(out / "predictions.csv", index=False)
    (out / "history.json").write_text(json.dumps(hist_all))
    summary = {"created": stamp, "n_windows": len(meta), "classes": classes, "config": cfg, "spec": spec,
               "cnn_params": n_params(DopplerNet(len(classes), n_v=spec["n_v"], width=cnn_cfg["width"])),
               "results": {}}
    for (protocol, model), g in pdf.groupby(["protocol", "model"]):
        trial = g.merge(meta[["source"]], left_on="row", right_index=True)
        trial = trial[trial["source"] == "trial"]
        summary["results"][f"{protocol}/{model}"] = {
            "accuracy": accuracy_score(trial.y_true, trial.y_pred),
            "balanced_accuracy": balanced_accuracy_score(trial.y_true, trial.y_pred),
            "macro_f1": f1_score(trial.y_true, trial.y_pred, average="macro"),
            "n": len(trial),
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    latest = ROOT / "runs" / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(out.name)
    print(json.dumps(summary["results"], indent=1), flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min → {out}", flush=True)
    return out


if __name__ == "__main__":
    main()
