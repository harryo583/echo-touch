"""Loads an exported model (models/<name>/) and classifies one Doppler image."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from echotouch.dataset.windows import WindowSpec
from echotouch.model.cnn import DopplerNet
from echotouch.model.features import features


class Classifier:
    def __init__(self, model_dir: Path):
        model_dir = Path(model_dir).resolve()
        self.info = json.loads((model_dir / "model.json").read_text())
        self.name = self.info["name"]
        self.classes: list[str] = self.info["classes"]
        self.spec = WindowSpec(**self.info["spec"])
        self.velocity = self.spec.velocity
        self.cnn = DopplerNet(len(self.classes), n_v=self.spec.n_v, width=self.info["cnn"]["width"],
                              p_drop=self.info["cnn"]["dropout"])
        self.cnn.load_state_dict(torch.load(model_dir / "cnn.pt", map_location="cpu", weights_only=True))
        self.cnn.eval()
        torch.set_num_threads(2)  # leave cores for audio and UI
        with open(model_dir / "gbm.pkl", "rb") as f:
            self.gbm = pickle.load(f)

    @torch.no_grad()
    def predict(self, img: np.ndarray) -> np.ndarray:
        """Ensemble probabilities (CNN + boosted trees) for one image [2, n_v, n_t]."""
        p_cnn = torch.softmax(self.cnn(torch.from_numpy(img[None].astype(np.float32))), dim=1)[0].numpy()
        f, _ = features(img, self.velocity)
        p_gbm = self.gbm.predict_proba(f[None])[0]
        return (p_cnn + p_gbm) / 2
