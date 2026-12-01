"""Unseen-person accuracy vs number of training people: `python -m echotouch.model.learning_curve`.

For every person P and every k = 1 … (people − 1), train on each subset of k *other* people
(capped at --max-subsets random subsets per k) and test on P's prompted trials. Same windows,
features, models and settings as `echotouch.model.run`. Writes <run>/learning_curve.csv
(default run: runs/latest), which the results notebook plots.
"""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

from echotouch.config import ROOT
from echotouch.dataset.windows import load
from echotouch.model.cnn import predict_proba, train_model


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "runs" / "latest"))
    ap.add_argument("--max-subsets", type=int, default=4, help="random training subsets per (person, k)")
    args = ap.parse_args(argv)
    run = Path(args.run).resolve()
    cfg = yaml.safe_load(open(ROOT / "configs" / "train.yaml"))
    X, meta, spec = load(ROOT / cfg["cache"])
    X = X.astype(np.float32)
    classes = cfg["classes"]
    y = meta["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    F = np.load(run / "features.npz", allow_pickle=True)["F"]
    swap = np.arange(len(classes))
    swap[classes.index("swipe_left")], swap[classes.index("swipe_right")] = (
        classes.index("swipe_right"), classes.index("swipe_left"))
    onset_frac = spec["pre_s"] / spec["win_s"]
    people = sorted(meta["participant"].unique())
    rng = np.random.default_rng(cfg["seed"])
    rows, t0 = [], time.time()
    for test in people:
        others = [p for p in people if p != test]
        te = ((meta["participant"] == test) & (meta["source"] == "trial")).to_numpy()
        for k in range(1, len(others) + 1):
            subsets = list(itertools.combinations(others, k))
            if len(subsets) > args.max_subsets:
                subsets = [subsets[i] for i in rng.choice(len(subsets), args.max_subsets, replace=False)]
            for sub in subsets:
                tr = meta["participant"].isin(sub).to_numpy()
                gbm = HistGradientBoostingClassifier(random_state=cfg["seed"], **cfg["gbm"])
                gbm.fit(F[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
                cnn, _ = train_model(X[tr], y[tr], len(classes), cfg["cnn"], swap, onset_frac, seed=cfg["seed"])
                pg, pc = gbm.predict_proba(F[te]), predict_proba(cnn, X[te])
                for name, P in (("gbm", pg), ("cnn", pc), ("ensemble", (pg + pc) / 2)):
                    rows.append({"test_person": test, "n_train_people": k, "train_people": "+".join(sub),
                                 "n_train_windows": int(tr.sum()), "model": name,
                                 "accuracy": accuracy_score(y[te], P.argmax(1)),
                                 "macro_f1": f1_score(y[te], P.argmax(1), average="macro")})
                ens = rows[-1]
                print(f"  test {test}  train {'+'.join(sub):40}  ens acc {ens['accuracy']:.3f}  F1 {ens['macro_f1']:.3f}"
                      f"  ({time.time() - t0:.0f}s)", flush=True)
    out = run / "learning_curve.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}", flush=True)
    return out


if __name__ == "__main__":
    main()
