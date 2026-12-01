import time

import numpy as np

from echotouch.config import load_collect, load_tones
from echotouch.dataset.windows import DopplerImager, WindowSpec

RT = WindowSpec(win_s=1.2, pre_s=0.3, static_mode="pre")


def test_causal_image_shape():
    im = DopplerImager([18000, 18500], [0, 1], RT)
    z = (np.ones((2, im.static_n + im.span)) + 0.01j).astype(np.complex64)
    img = im.from_raw_pre(z)
    assert img.shape == (2, RT.n_v, RT.n_t)
    assert im.from_raw_pre(z[:, :-5]) is None


class FakeClassifier:
    name = "fake"
    classes = ["tap", "double_tap", "push", "pull", "swipe_left", "swipe_right", "none"]
    spec = RT
    info = {"train_windows": 0, "train_people": []}

    def predict(self, img):
        assert img.shape == (2, RT.n_v, RT.n_t) and np.isfinite(img).all()
        p = np.full(7, 0.05)
        p[0] = 0.7
        return p


def test_engine_end_to_end_in_simulation():
    from echotouch.runtime.engine import Engine

    eng = Engine(FakeClassifier(), load_tones(), load_collect(), sim=True, calib_s=1.5)
    eng.start()
    try:
        seen = []
        t0 = time.monotonic()
        while time.monotonic() - t0 < 15:
            try:
                ev = eng.events.get(timeout=0.2)
            except Exception:
                continue
            seen.append(ev)
            if ev["type"] == "ready":
                eng.simulate("tap")
            if ev["type"] == "gesture":
                break
        types = [e["type"] for e in seen]
        assert "ready" in types and "onset" in types and "gesture" in types, types
        g = next(e for e in seen if e["type"] == "gesture")
        assert g["label"] == "tap" and 0.8 < g["latency_s"] < 1.6
        assert len(eng.sonar) > 50 and eng.sonar[-1].shape == (2, RT.n_v)
    finally:
        eng.stop()


class FakeEngine:
    def __init__(self):
        import queue
        from collections import deque

        self.events, self.sonar = queue.Queue(), deque()
        self.level_db, self.status, self.error, self.sim_mode = 0.0, "ready", None, False
        self.clf = FakeClassifier()


_APP = []  # keep the QApplication alive for the whole test session


def _stage(tmp_path):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    from echotouch.runtime.ui import Stage

    if not _APP:
        _APP.append(QApplication.instance() or QApplication([]))
    st = Stage(FakeEngine(), threshold=0.55, system_actions=False, windowed=True, photos_dir=tmp_path)
    st.mode = "deck"
    return st


def test_gesture_policy(tmp_path):
    st = _stage(tmp_path)
    start = st.idx
    st.handle("swipe_left", 0.40)                 # below threshold: ignored
    assert st.idx == start
    st.handle("swipe_left", 0.90)                 # browse
    assert st.idx == start + 1
    st.handle("swipe_right", 0.90)                # the hand coming back: suppressed
    assert st.idx == start + 1 and "return stroke" in st.toasts[-1].sub
    st.handle("swipe_right", 1.0, source="key")   # keys always act
    assert st.idx == start
    st.handle("push", 0.9)                        # open the card
    assert st.mode == "open"
    st.handle("double_tap", 0.9)                  # back
    assert st.mode == "deck"


def test_desktop_mode_round_trip(tmp_path):
    st = _stage(tmp_path)
    st.idx = [c.key for c in __import__("echotouch.runtime.ui", fromlist=["CARDS"]).CARDS].index("desktop")
    st.handle("push", 0.9)
    assert st.mode == "system" and st.hud is not None
    st.handle("double_tap", 0.9)
    assert st.mode == "deck"


def test_volume_never_below_floor(tmp_path):
    st = _stage(tmp_path)
    st.volume = 40
    for _ in range(3):
        st.change_volume(-10)
    assert st.volume == 30
