import numpy as np
import torch

from echotouch.dataset.windows import WindowSpec, _interp_matrix
from echotouch.model.cnn import DopplerNet, augment, n_params
from echotouch.model.features import features


def test_interp_matrix_matches_numpy():
    xs, xd = np.linspace(-3, 3, 50), np.linspace(-2, 2, 64)
    y = np.random.default_rng(0).random(50)
    assert np.allclose(_interp_matrix(xs, xd) @ y, np.interp(xd, xs, y))


def test_network_shapes_and_size():
    spec = WindowSpec()
    m = DopplerNet(7, n_v=spec.n_v)
    out = m(torch.randn(4, 2, spec.n_v, spec.n_t))
    assert out.shape == (4, 7) and 50_000 < n_params(m) < 150_000


def test_mirror_augmentation_swaps_swipe_labels():
    x = torch.randn(8, 2, 64, 160)
    y = torch.tensor([4] * 8)  # swipe_left
    swap = torch.tensor([0, 1, 2, 3, 5, 4, 6])
    _, y2 = augment(x, y, swap, 0.1875, torch.Generator().manual_seed(0), p_swap=1.0)
    assert (y2 == 5).all()


def test_features_capture_direction():
    spec = WindowSpec()
    v = spec.velocity
    img = np.full((2, spec.n_v, spec.n_t), -60.0, dtype=np.float32)
    img[:, v > 0.5, 40:60] = -20.0  # a burst toward the laptop
    f, names = features(img, v)
    d = dict(zip(names, f))
    assert d["L_pos_neg_ratio"] > 1 and d["L_cent_mean"] > 0.3 and len(names) == len(set(names))
