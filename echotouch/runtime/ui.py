"""EchoTouch Stage: the full-screen gesture UI (PyQt6, custom-painted at 60 fps).

Deck of cards (swipe ← → to browse, PUSH to open, DOUBLE TAP to go back):
  Guide    what each gesture does
  Sonar    the live ultrasonic Doppler view, full screen
  Photos   your pictures: swipe to flip, TAP slideshow, PUSH zoom
  Music    TAP play/pause, swipe = previous/next track, PUSH/PULL volume
  Desktop  hand the gestures to macOS: swipe switches desktops, PUSH/PULL volume, TAP play/pause;
           the window shrinks to a small floating panel; DOUBLE TAP brings the stage back
Always visible: instant motion pulse, the recognised gesture + confidence, the live sonar strip.
Exit: click ✕ (top right), right-click anywhere, or Esc. Keys 1–6 / arrows fire gestures by hand.
"""

from __future__ import annotations

import math
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import (QBrush, QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap,
                         QRadialGradient)
from PyQt6.QtWidgets import QApplication, QWidget

from echotouch.runtime import actions

BG0, BG1 = QColor("#07090c"), QColor("#121820")
FG, MUTED, ACCENT = QColor("#eef2f6"), QColor("#8592a0"), QColor("#3ddc84")
WARN = QColor("#ffb347")

GESTURE_UI = {
    "tap": ("●", "Tap"), "double_tap": ("●●", "Double tap"), "push": ("⇥", "Push"), "pull": ("⇤", "Pull"),
    "swipe_left": ("←", "Swipe left"), "swipe_right": ("→", "Swipe right"), "none": ("·", "—"),
}
SLIDE_S = 6.0  # seconds per picture in the slideshow
INVERSE = {"swipe_left": "swipe_right", "swipe_right": "swipe_left", "push": "pull", "pull": "push"}
KEYS = {Qt.Key.Key_1: "tap", Qt.Key.Key_2: "double_tap", Qt.Key.Key_3: "push", Qt.Key.Key_4: "pull",
        Qt.Key.Key_5: "swipe_left", Qt.Key.Key_6: "swipe_right", Qt.Key.Key_Left: "swipe_left",
        Qt.Key.Key_Right: "swipe_right", Qt.Key.Key_Up: "push", Qt.Key.Key_Down: "pull",
        Qt.Key.Key_Space: "tap", Qt.Key.Key_Return: "double_tap"}


def _magma_lut() -> np.ndarray:
    stops = np.array([[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122],
                      [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]], float)
    x = np.linspace(0, 1, len(stops))
    t = np.linspace(0, 1, 256)
    rgb = np.stack([np.interp(t, x, stops[:, c]) for c in range(3)], 1).astype(np.uint32)
    return (0xFF << 24) | (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]


LUT = _magma_lut()


def ease(cur: float, target: float, dt: float, k: float = 12.0) -> float:
    """Critically damped approach: smooth, frame-rate independent."""
    return target + (cur - target) * math.exp(-k * dt)


@dataclass
class Card:
    key: str
    title: str
    subtitle: str
    glyph: str
    c0: str
    c1: str


CARDS = [
    Card("guide", "Guide", "What your hands can do", "✋", "#1d2b53", "#3b4d8f"),
    Card("sonar", "Sonar", "See the echoes of your hand", "◉", "#3a0f45", "#a33a6b"),
    Card("photos", "Photos", "Screensaver views · swipe to explore", "▣", "#0f3b3a", "#2a8c7a"),
    Card("music", "Music", "Play, pause, skip, volume", "♫", "#402010", "#c0602a"),
    Card("desktop", "Desktop", "Control your Mac from the air", "⌘", "#16263a", "#2f6fa8"),
]


@dataclass
class Toast:
    text: str
    sub: str
    color: QColor
    t0: float = field(default_factory=time.monotonic)
    dur: float = 1.6


# The macOS aerial screensaver keeps one full-HD still per category here (Landscapes, Underwater,
# Space, Cities). They are read in place, never copied into the project.
SCREENSAVER_DIR = Path("/Library/Application Support/com.apple.idleassetsd/snapshots")
SCREENSAVER_ORDER = ["A33A55D9", "8BE8B524", "55B7C95D", "5EF41171"]  # landscapes, underwater, space, cities


def screensaver_stills() -> list[Path]:
    if not SCREENSAVER_DIR.exists():
        return []
    files = list(SCREENSAVER_DIR.glob("category-preview-*.jpg"))
    rank = lambda f: next((i for i, k in enumerate(SCREENSAVER_ORDER) if k in f.name), len(SCREENSAVER_ORDER))
    return sorted(files, key=lambda f: (rank(f), f.name))


class Photos:
    """Pictures for the Photos card, loaded in the background (QImage is thread-safe; pixmaps are
    made on the UI thread). Default: the macOS aerial screensaver stills; --photos DIR: your own."""

    def __init__(self, folder: Path | None):
        self.folder = folder
        self.images: list[QImage] = []
        self.pix: dict[int, QPixmap] = {}
        self.source = ""
        self.done = False
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        found: list[Path] = []
        if self.folder is None:
            found = screensaver_stills()
            self.source = "macOS aerial screensaver"
        if not found:
            found = self._scan([self.folder] if self.folder else
                               [Path.home() / "Pictures", Path.home() / "Desktop", Path.home() / "Downloads"])
            self.source = str(self.folder) if self.folder else "your Pictures"
        for p in found[:60]:
            img = QImage(str(p))
            if img.isNull() or max(img.width(), img.height()) < 800:  # skip thumbnails
                continue
            if max(img.width(), img.height()) > 2400:
                img = img.scaled(2400, 2400, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.images.append(img)
        self.done = True

    @staticmethod
    def _scan(roots) -> list[Path]:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
        found = []
        for root in roots:
            if not root or not root.exists():
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if not d.startswith(".") and not d.endswith((".photoslibrary", ".app"))]
                found += [Path(dirpath) / fn for fn in sorted(filenames) if Path(fn).suffix.lower() in exts]
                if len(found) >= 60 or dirpath.count(os.sep) - str(root).count(os.sep) > 3:
                    dirnames[:] = []
            if len(found) >= 60:
                break
        return found[:60]

    def pixmap(self, i: int) -> QPixmap | None:
        if not self.images:
            return None
        i %= len(self.images)
        if i not in self.pix:
            self.pix[i] = QPixmap.fromImage(self.images[i])
        return self.pix[i]


class Stage(QWidget):
    def __init__(self, engine, threshold: float = 0.45, photos_dir: Path | None = None, system_actions: bool = True,
                 windowed: bool = False):
        super().__init__()
        self.engine, self.threshold, self.system_actions, self.windowed = engine, threshold, system_actions, windowed
        self.setWindowTitle("EchoTouch")
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.mode = "calibrating"          # calibrating | deck | open | system | error
        self.idx, self.pos = 1, 1.0        # start on Sonar
        self.open_amt, self.open_target = 0.0, 0.0
        self.toasts: list[Toast] = []
        self.pulses: list[float] = []
        self.pending_since: float | None = None
        self.probs: dict[str, float] = {}
        self.last_fired: tuple[str, float] = ("", 0.0)
        self.history: list[tuple[str, float, float]] = []   # (label, prob, time)
        self.photos = Photos(photos_dir)
        self.photo_i, self.photo_pos, self.photo_zoom, self.photo_zoom_t = 0, 0.0, 1.0, 1.0  # 1 = fill the screen
        self.photo_t0 = time.monotonic()  # when the current picture appeared (slow zoom/drift)
        self.slideshow, self.slide_next = False, 0.0
        self.playing = False
        self.volume = actions.get_volume() or 50
        self.volume_shown = 0.0
        self.sonar_frozen = None
        self._sonar_floor: float | None = None
        self.notice: tuple[str, float] | None = None
        self.close_rect = QRectF()
        self.hud: Hud | None = None
        self._t = time.monotonic()
        self._fps = 60.0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._frame)
        self.timer.start(16)

    # ---- event pump ------------------------------------------------------------------------------
    def _frame(self):
        now = time.monotonic()
        dt = min(0.1, now - self._t)
        self._t = now
        self._fps = 0.9 * self._fps + 0.1 * (1 / max(dt, 1e-3))
        while True:
            try:
                ev = self.engine.events.get_nowait()
            except queue.Empty:
                break
            self._on_engine(ev)
        if self.slideshow and now > self.slide_next and self.mode == "open" and self.current().key == "photos":
            self._photo_step(1)
            self.slide_next = now + SLIDE_S
        self.pos = ease(self.pos, self.idx, dt, 10)
        self.open_amt = ease(self.open_amt, self.open_target, dt, 11)
        self.photo_pos = ease(self.photo_pos, self.photo_i, dt, 10)
        self.photo_zoom = ease(self.photo_zoom, self.photo_zoom_t, dt, 9)
        self.toasts = [t for t in self.toasts if now - t.t0 < t.dur]
        self.pulses = [p for p in self.pulses if now - p < 1.2]
        if self.pending_since and now - self.pending_since > 2.5:
            self.pending_since = None
        if self.mode == "system" and self.hud:
            self.hud.update()
        else:
            self.update()

    def _on_engine(self, ev: dict):
        t = ev["type"]
        if t == "ready":
            self.mode = "deck"
            self.toast("Ready", "Try a swipe ←  or  →", ACCENT)
        elif t == "error":
            self.notice = (ev["message"], time.monotonic())
            if self.mode == "calibrating":
                self.mode = "error"
        elif t == "onset":
            self.pulses.append(time.monotonic())
            self.pending_since = time.monotonic()
        elif t == "gesture":
            self.pending_since = None
            self.probs = ev["probs"]
            self.handle(ev["label"], ev["prob"], source="sonar")

    # ---- gesture policy ------------------------------------------------------------------------------
    def handle(self, label: str, prob: float, source: str = "sonar"):
        now = time.monotonic()
        icon, name = GESTURE_UI.get(label, ("?", label))
        if label == "none" or (source == "sonar" and prob < self.threshold):
            self.toast("?", f"not sure ({name} {prob:.0%})" if label != "none" else "no gesture", MUTED, dur=0.9)
            return
        last, t_last = self.last_fired
        if source == "sonar" and INVERSE.get(last) == label and now - t_last < 1.5:
            self.toast("↩", f"return stroke ignored ({name})", MUTED, dur=0.8)
            return
        self.last_fired = (label, now)
        self.history = (self.history + [(label, prob, now)])[-8:]
        self.toast(icon, f"{name}  {prob:.0%}" if source == "sonar" else f"{name}  (key)", FG)
        self.dispatch(label)

    def dispatch(self, g: str):
        card = self.current()
        if self.mode == "deck":
            if g == "swipe_left":
                self.go(+1)
            elif g == "swipe_right":
                self.go(-1)
            elif g == "push":
                self.open_card()
            elif g == "tap":
                self.quick_action(card)
            elif g in ("pull", "double_tap"):
                self.toast("✋", "Push to open a card", MUTED, dur=1.0)
        elif self.mode == "open":
            if g == "double_tap" or (g == "pull" and card.key not in ("music",)):
                self.close_card()
            elif card.key == "photos":
                if g in ("swipe_left", "swipe_right"):
                    self._photo_step(1 if g == "swipe_left" else -1)
                elif g == "tap":
                    self.slideshow = not self.slideshow
                    self.slide_next = time.monotonic() + SLIDE_S
                    self.toast("▶" if self.slideshow else "❚❚", "slideshow on" if self.slideshow else "slideshow off", ACCENT)
                elif g == "push":
                    self.photo_zoom_t = 0.0 if self.photo_zoom_t > 0.5 else 1.0
            elif card.key == "music":
                self.music(g)
            elif card.key == "sonar" and g == "tap":
                self.quick_action(card)
        elif self.mode == "system":
            if g == "double_tap":
                self.leave_system()
            elif g == "swipe_left":
                self.act(actions.desktop_right, "next desktop")
            elif g == "swipe_right":
                self.act(actions.desktop_left, "previous desktop")
            elif g in ("push", "pull"):
                self.change_volume(+10 if g == "push" else -10)
            elif g == "tap":
                self.act(actions.play_pause, "play / pause")

    # ---- actions ---------------------------------------------------------------------------------
    def current(self) -> Card:
        return CARDS[self.idx]

    def go(self, d: int):
        n = self.idx + d
        if 0 <= n < len(CARDS):
            self.idx = n
        else:
            self.pos += 0.12 * d  # rubber-band at the ends

    def open_card(self):
        c = self.current()
        if c.key == "desktop":
            return self.enter_system()
        self.mode, self.open_target = "open", 1.0
        if c.key == "photos":  # opens straight into a screensaver-style slideshow
            self.slideshow, self.slide_next = True, time.monotonic() + SLIDE_S

    def close_card(self):
        self.mode, self.open_target = "deck", 0.0
        self.slideshow = False

    def quick_action(self, c: Card):
        if c.key == "music":
            self.music("tap")
        elif c.key == "photos":
            self.open_card()
        elif c.key == "sonar":
            self.sonar_frozen = None if self.sonar_frozen is not None else list(self.engine.sonar)
            self.toast("❄" if self.sonar_frozen is not None else "◉", "frozen" if self.sonar_frozen is not None else "live", ACCENT)
        elif c.key == "desktop":
            self.enter_system()
        else:
            self.go(+1)

    def music(self, g: str):
        if g == "tap":
            self.playing = not self.playing
            self.act(actions.play_pause, "play / pause")
        elif g == "swipe_left":
            self.act(actions.next_track, "next track")
        elif g == "swipe_right":
            self.act(actions.previous_track, "previous track")
        elif g in ("push", "pull"):
            self.change_volume(+10 if g == "push" else -10)

    def change_volume(self, d: int):
        # Never below 30 %: the probe plays through the system volume, so sensing needs it.
        target = max(30, min(100, self.volume + d))
        if self.system_actions:
            actions.run_async(actions.set_volume, None, target)
        self.volume = target
        self.volume_shown = time.monotonic()
        if target == 30 and d < 0:
            self.toast("🔈", "30% is the minimum (sonar needs sound)", WARN, dur=1.4)

    def act(self, fn, label: str):
        if not self.system_actions:
            self.toast("✓", f"{label} (actions disabled)", MUTED, dur=1.0)
            return

        def done(res):
            ok, msg = res
            if not ok:
                self.notice = (msg or f"{label} failed", time.monotonic())
        actions.run_async(fn, done)

    def _photo_step(self, d: int):
        n = len(self.photos.images)
        if n:
            self.photo_i += d
            self.photo_t0 = time.monotonic()

    def enter_system(self):
        self.mode = "system"
        self.open_target = 0.0
        if self.hud is None:
            self.hud = Hud(self)
        self.hud.show_corner()
        if not self.windowed:
            self.showNormal()
        QTimer.singleShot(250, self.hide)

    def leave_system(self):
        self.mode = "deck"
        if self.hud:
            self.hud.hide()
        if self.windowed:
            self.show()
        else:
            self.showFullScreen()
        self.raise_()
        self.activateWindow()
        self.toast("⌂", "Back to the stage", ACCENT)

    def toast(self, text: str, sub: str, color: QColor, dur: float = 1.6):
        self.toasts = [t for t in self.toasts if t.color != color or t.text != text][-2:] + [Toast(text, sub, color, dur=dur)]

    # ---- input --------------------------------------------------------------------------------------
    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape:
            return self.close()
        g = KEYS.get(e.key())
        if g:
            if e.modifiers() & Qt.KeyboardModifier.ShiftModifier and self.engine.sim_mode:
                self.engine.simulate(g)       # sim: let the simulated hand do it (full pipeline)
            else:
                self.handle(g, 1.0, source="key")

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.RightButton or self.close_rect.contains(e.position()):
            self.close()

    # ---- painting -----------------------------------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        W, H = self.width(), self.height()
        g = QLinearGradient(0, 0, 0, H)
        g.setColorAt(0, BG1)
        g.setColorAt(1, BG0)
        p.fillRect(self.rect(), g)
        strip_h = int(H * 0.2)
        content = QRectF(0, 0, W, H - strip_h)
        if self.mode == "calibrating":
            self._paint_calibrating(p, content)
        elif self.mode == "error":
            self._paint_center(p, content, "Can't hear the sonar", self.engine.error or "", WARN)
        else:
            self._paint_deck(p, content)
        self._paint_strip(p, QRectF(0, H - strip_h, W, strip_h))
        self._paint_overlays(p, content)
        self._paint_chrome(p, W, H)
        p.end()

    def _font(self, size: float, bold=False) -> QFont:
        f = QFont()
        f.setPointSizeF(size)
        f.setBold(bold)
        return f

    def _paint_center(self, p, r, title, sub, color=FG):
        p.setPen(color)
        p.setFont(self._font(40, True))
        p.drawText(r.adjusted(0, -60, 0, -60), Qt.AlignmentFlag.AlignCenter, title)
        p.setPen(MUTED)
        p.setFont(self._font(18))
        p.drawText(r.adjusted(0, 60, 0, 60), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, sub)

    def _paint_calibrating(self, p, r):
        t = time.monotonic()
        c = r.center()
        for k in range(3):
            ph = ((t * 0.6 + k / 3) % 1.0)
            rad = 40 + ph * 220
            col = QColor(ACCENT)
            col.setAlphaF(max(0.0, min(1.0, 0.5 * (1 - ph))))
            p.setPen(QPen(col, 3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(c, rad, rad)
        self._paint_center(p, r.adjusted(0, 260, 0, 260), "Listening to your room…",
                           "Keep your hands still for a few seconds")

    def _card_rect(self, content: QRectF, i: int) -> tuple[QRectF, float]:
        W, H = content.width(), content.height()
        cw, ch = W * 0.42, H * 0.62
        off = i - self.pos
        scale = max(0.55, 1 - 0.16 * abs(off))
        x = W / 2 + off * cw * 0.78
        rect = QRectF(x - cw * scale / 2, H * 0.53 - ch * scale / 2, cw * scale, ch * scale)
        if i == self.idx and self.open_amt > 0.001:
            full = content.adjusted(30, 70, -30, -20)
            a = self.open_amt
            rect = QRectF(rect.x() + (full.x() - rect.x()) * a, rect.y() + (full.y() - rect.y()) * a,
                          rect.width() + (full.width() - rect.width()) * a, rect.height() + (full.height() - rect.height()) * a)
        return rect, scale

    def _paint_deck(self, p, content):
        order = sorted(range(len(CARDS)), key=lambda i: -abs(i - self.pos))
        for i in order:
            if abs(i - self.pos) > 2.6:
                continue
            rect, scale = self._card_rect(content, i)
            if i != self.idx and self.open_amt > 0.05:
                p.setOpacity(max(0.0, 1 - self.open_amt * 1.5) * max(0.25, 1 - 0.35 * abs(i - self.pos)))
            else:
                p.setOpacity(max(0.25, 1 - 0.35 * abs(i - self.pos)))
            self._paint_card(p, CARDS[i], rect, i == self.idx)
        p.setOpacity(1.0)
        # Page dots.
        n = len(CARDS)
        y = content.height() - 18
        for i in range(n):
            col = QColor(FG if i == self.idx else MUTED)
            col.setAlphaF(max(0.0, min(1.0, 0.9 if i == self.idx else 0.35)))
            p.setBrush(col)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(content.width() / 2 + (i - (n - 1) / 2) * 18, y), 4, 4)

    def _paint_card(self, p, c: Card, r: QRectF, active: bool):
        path = QPainterPath()
        rad = 28
        path.addRoundedRect(r, rad, rad)
        g = QLinearGradient(r.topLeft(), r.bottomRight())
        g.setColorAt(0, QColor(c.c0))
        g.setColorAt(1, QColor(c.c1))
        p.fillPath(path, QBrush(g))
        if active:
            p.setPen(QPen(QColor(255, 255, 255, 70), 2))
            p.drawPath(path)
        p.save()
        p.setClipPath(path)
        inner = r.adjusted(28, 24, -28, -24)
        opened = active and self.open_amt > 0.6
        body = QRectF(inner.x(), inner.y() + 86, inner.width(), inner.height() - 100)
        if c.key == "sonar":
            self._paint_sonar(p, body, big=True)
        elif c.key == "photos":
            self._paint_photos(p, r, opened)  # full-bleed picture; the title sits on top
        elif c.key == "music":
            self._paint_music(p, body)
        elif c.key == "guide":
            self._paint_guide(p, body)
        elif c.key == "desktop":
            self._paint_desktop(p, body)
        p.restore()
        if not (opened and c.key == "photos"):
            p.setPen(FG)
            p.setFont(self._font(30 if not opened else 36, True))
            p.drawText(QRectF(inner.x(), inner.y(), inner.width(), 48), Qt.AlignmentFlag.AlignLeft, f"{c.glyph}  {c.title}")
            p.setPen(QColor(255, 255, 255, 170))
            p.setFont(self._font(15))
            p.drawText(QRectF(inner.x(), inner.y() + 48, inner.width(), 30), Qt.AlignmentFlag.AlignLeft, c.subtitle)

    def _sonar_image(self, cols) -> QImage | None:
        if not cols:
            return None
        A = np.stack(cols, axis=2)  # [2, n_v, T]
        A = np.concatenate([A[0][::-1], A[1][::-1]], axis=0)  # left on top, + velocity up
        # Colour scale follows the room's noise level: median → dark, +42 dB → bright.
        floor = float(np.median(A))
        self._sonar_floor = floor if self._sonar_floor is None else 0.9 * self._sonar_floor + 0.1 * floor
        x = np.clip((A - self._sonar_floor - 3) / 42, 0, 1)
        idx = (x * 255).astype(np.uint8)
        rgb = np.ascontiguousarray(LUT[idx])
        img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 4, QImage.Format.Format_RGB32)
        img._keep = rgb  # keep the buffer alive
        return img

    def _paint_sonar(self, p, r: QRectF, big=False, n_cols: int | None = None):
        cols = self.sonar_frozen if self.sonar_frozen is not None else list(self.engine.sonar)
        if n_cols:
            cols = cols[-n_cols:]
        img = self._sonar_image(cols)
        if img is None:
            return
        p.drawImage(r, img)
        p.setPen(QPen(QColor(255, 255, 255, 60), 1))
        p.drawLine(QPointF(r.left(), r.center().y()), QPointF(r.right(), r.center().y()))
        if big:
            p.setPen(QColor(255, 255, 255, 150))
            p.setFont(self._font(11))
            p.drawText(QRectF(r.x() + 8, r.y() + 4, 300, 18), Qt.AlignmentFlag.AlignLeft, "LEFT speaker  ·  ↑ toward you")
            p.drawText(QRectF(r.x() + 8, r.center().y() + 4, 300, 18), Qt.AlignmentFlag.AlignLeft, "RIGHT speaker")

    def _paint_photos(self, p, r: QRectF, opened: bool):
        imgs = self.photos.images
        if not imgs:
            p.setPen(QColor(255, 255, 255, 180))
            p.setFont(self._font(16))
            msg = "Loading photos…" if not self.photos.done else "No photos found.\nRun with --photos <folder>"
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, msg)
            return
        n = len(imgs)
        now = time.monotonic()
        fill = self.photo_zoom > 0.5
        for k in (-1, 0, 1):
            i = round(self.photo_pos) + k
            off = i - self.photo_pos
            pm = self.photos.pixmap(i)
            if pm is None:
                continue
            box = QRectF(r.x() + off * r.width(), r.y(), r.width(), r.height())
            mode = Qt.AspectRatioMode.KeepAspectRatioByExpanding if fill else Qt.AspectRatioMode.KeepAspectRatio
            sz = pm.size().scaled(int(box.width()), int(box.height()), mode)
            # Screensaver feel: each picture slowly zooms in and drifts while it's on screen.
            z, dx, dy = 1.0, 0.0, 0.0
            if fill:
                ph = min(1.0, (now - self.photo_t0) / (SLIDE_S + 2)) if i == self.photo_i else 0.0
                z = 1.04 + 0.08 * ph
                ang = (i % 4) * math.pi / 2 + 0.6
                dx, dy = math.cos(ang) * 0.025 * ph * box.width(), math.sin(ang) * 0.02 * ph * box.height()
            w, h = sz.width() * z, sz.height() * z
            tgt = QRectF(box.center().x() - w / 2 + dx, box.center().y() - h / 2 + dy, w, h)
            p.save()
            p.setClipRect(box.intersected(r), Qt.ClipOperation.IntersectClip)  # zoomed neighbours must not bleed in
            p.drawPixmap(tgt, pm, QRectF(pm.rect()))
            p.restore()
        # Soft vignette so titles and counters stay readable on bright pictures.
        vg = QLinearGradient(r.topLeft(), r.bottomLeft())
        vg.setColorAt(0, QColor(0, 0, 0, 110))
        vg.setColorAt(0.35, QColor(0, 0, 0, 0))
        vg.setColorAt(0.8, QColor(0, 0, 0, 0))
        vg.setColorAt(1, QColor(0, 0, 0, 120))
        p.fillRect(r, vg)
        if opened:
            p.setPen(QColor(255, 255, 255, 210))
            p.setFont(self._font(13))
            state = "  ·  slideshow ▶" if self.slideshow else "  ·  paused"
            p.drawText(r.adjusted(24, 0, -24, -16), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight,
                       f"{self.photos.source}   ·   {self.photo_i % n + 1} / {n}{state}")

    def _paint_music(self, p, r: QRectF):
        c = r.center()
        rad = min(r.width(), r.height()) * 0.28
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 40))
        p.drawEllipse(c, rad, rad)
        p.setPen(FG)
        p.setFont(self._font(rad * 0.55, True))
        p.drawText(QRectF(c.x() - rad, c.y() - rad, 2 * rad, 2 * rad), Qt.AlignmentFlag.AlignCenter, "❚❚" if self.playing else "▶")
        # Volume arc.
        p.setPen(QPen(QColor(255, 255, 255, 50), 8, cap=Qt.PenCapStyle.RoundCap))
        arc = QRectF(c.x() - rad - 22, c.y() - rad - 22, 2 * rad + 44, 2 * rad + 44)
        p.drawArc(arc, 225 * 16, -270 * 16)
        p.setPen(QPen(ACCENT, 8, cap=Qt.PenCapStyle.RoundCap))
        p.drawArc(arc, 225 * 16, int(-270 * 16 * self.volume / 100))
        p.setPen(QColor(255, 255, 255, 190))
        p.setFont(self._font(13))
        big = r.width() > 800
        p.drawText(QRectF(r.x(), r.bottom() - 28, r.width(), 24), Qt.AlignmentFlag.AlignCenter,
                   f"volume {self.volume}%   ·   tap ▶/❚❚   ·   swipe ⏮ ⏭   ·   push / pull  volume" if big
                   else f"volume {self.volume}%   ·   push to open")

    def _paint_guide(self, p, r: QRectF):
        from PyQt6.QtGui import QFontMetrics

        rows = [("← →", "Swipe", "browse · flip photos · skip tracks"), ("⇥", "Push", "open a card · louder"),
                ("⇤", "Pull", "close · quieter"), ("●", "Tap", "play / pause · card action"),
                ("●●", "Double tap", "go back"), ("✕", "Click ✕ / right-click", "quit")]
        h = r.height() / len(rows)
        c1, c2 = r.width() * 0.16, r.width() * 0.42
        for k, (ic, name, what) in enumerate(rows):
            y = r.y() + k * h
            p.setPen(FG)
            p.setFont(self._font(min(26, h * 0.42), True))
            p.drawText(QRectF(r.x(), y, c1, h), Qt.AlignmentFlag.AlignVCenter, ic)
            f = self._font(min(18, h * 0.3), True)
            p.setFont(f)
            p.drawText(QRectF(r.x() + c1, y, c2 - c1, h), Qt.AlignmentFlag.AlignVCenter,
                       QFontMetrics(f).elidedText(name, Qt.TextElideMode.ElideRight, int(c2 - c1 - 8)))
            p.setPen(QColor(255, 255, 255, 170))
            f = self._font(min(15, h * 0.26))
            p.setFont(f)
            p.drawText(QRectF(r.x() + c2, y, r.width() - c2, h), Qt.AlignmentFlag.AlignVCenter,
                       QFontMetrics(f).elidedText(what, Qt.TextElideMode.ElideRight, int(r.width() - c2)))

    def _paint_desktop(self, p, r: QRectF):
        p.setPen(QColor(255, 255, 255, 200))
        p.setFont(self._font(16))
        txt = ("PUSH to hand control to your Mac:\n\n←  →   switch desktops\n⇥  ⇤   volume up / down\n●        play / pause\n●●      come back here")
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, txt)

    def _paint_strip(self, p, r: QRectF):
        p.fillRect(r, QColor(0, 0, 0, 120))
        son = QRectF(r.x() + 24, r.y() + 16, r.width() * 0.62, r.height() - 32)
        clip = QPainterPath()
        clip.addRoundedRect(son, 12, 12)
        p.save()
        p.setClipPath(clip)
        p.fillRect(son, QColor(0, 0, 4))
        self._paint_sonar(p, son, n_cols=300)
        # Motion pulse sweep where an onset was detected.
        now = time.monotonic()
        for t0 in self.pulses:
            a = 1 - (now - t0) / 1.2
            col = QColor(ACCENT)
            col.setAlphaF(max(0.0, min(1.0, 0.35 * a)))
            x = son.right() - (now - t0) / 6.0 * son.width()
            p.fillRect(QRectF(x - 3, son.top(), 6, son.height()), col)
        p.restore()
        p.setPen(MUTED)
        p.setFont(self._font(10))
        p.drawText(QRectF(son.x(), son.bottom() + 1, son.width(), 14), Qt.AlignmentFlag.AlignRight, "live sonar · last 6 s")
        # Probability bars of the last classification.
        bars = QRectF(son.right() + 30, r.y() + 18, r.right() - son.right() - 60, r.height() - 36)
        names = ["tap", "double_tap", "push", "pull", "swipe_left", "swipe_right", "none"]
        bh = bars.height() / len(names)
        best = max(self.probs, key=self.probs.get) if self.probs else None
        for k, n in enumerate(names):
            y = bars.y() + k * bh
            v = self.probs.get(n, 0.0)
            p.setPen(FG if n == best else MUTED)
            p.setFont(self._font(min(12, bh * 0.55), n == best))
            p.drawText(QRectF(bars.x(), y, 100, bh), Qt.AlignmentFlag.AlignVCenter, GESTURE_UI[n][1])
            track = QRectF(bars.x() + 104, y + bh * 0.3, bars.width() - 150, bh * 0.4)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 25))
            p.drawRoundedRect(track, 3, 3)
            p.setBrush(ACCENT if n == best and v >= self.threshold else QColor(255, 255, 255, 110))
            p.drawRoundedRect(QRectF(track.x(), track.y(), track.width() * v, track.height()), 3, 3)
            p.setPen(MUTED)
            p.drawText(QRectF(track.right() + 6, y, 40, bh), Qt.AlignmentFlag.AlignVCenter, f"{v:.0%}" if self.probs else "")

    def _paint_overlays(self, p, content: QRectF):
        now = time.monotonic()
        # Instant feedback: a ripple from the bottom centre at each motion onset.
        for t0 in self.pulses:
            a = (now - t0) / 1.2
            col = QColor(ACCENT)
            col.setAlphaF(max(0.0, min(1.0, 0.45 * (1 - a))))
            p.setPen(QPen(col, 4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            rad = 30 + a * content.width() * 0.25
            p.drawEllipse(QPointF(content.center().x(), content.bottom()), rad, rad * 0.6)
        if self.pending_since:
            k = int((now - self.pending_since) * 6) % 4
            p.setPen(ACCENT)
            p.setFont(self._font(28, True))
            p.drawText(QRectF(0, 18, content.width(), 50), Qt.AlignmentFlag.AlignCenter, "•" * (k + 1))
        # Recognised gesture.
        for t in self.toasts[-1:]:
            a = (now - t.t0) / t.dur
            alpha = min(1.0, (1 - a) * 3) if a > 0.5 else min(1.0, a * 8)
            rise = 12 * (1 - min(1, a * 4))
            p.setOpacity(alpha)
            box = QRectF(content.center().x() - 260, 14 + rise, 520, 66)
            path = QPainterPath()
            path.addRoundedRect(box, 33, 33)
            p.fillPath(path, QColor(20, 26, 33, 230))
            p.setPen(t.color)
            p.setFont(self._font(26, True))
            p.drawText(QRectF(box.x() + 24, box.y(), 80, box.height()), Qt.AlignmentFlag.AlignVCenter, t.text)
            p.setPen(FG)
            p.setFont(self._font(17))
            p.drawText(QRectF(box.x() + 100, box.y(), box.width() - 120, box.height()), Qt.AlignmentFlag.AlignVCenter, t.sub)
            p.setOpacity(1.0)
        # Volume overlay.
        if now - self.volume_shown < 1.4:
            a = 1 - (now - self.volume_shown) / 1.4
            p.setOpacity(min(1.0, a * 3))
            box = QRectF(content.right() - 90, content.center().y() - 140, 46, 280)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(20, 26, 33, 220))
            p.drawRoundedRect(box, 23, 23)
            p.setBrush(ACCENT)
            fill = box.adjusted(8, 8, -8, -8)
            h = fill.height() * self.volume / 100
            p.drawRoundedRect(QRectF(fill.x(), fill.bottom() - h, fill.width(), h), 15, 15)
            p.setOpacity(1.0)
        if self.notice and now - self.notice[1] < 6:
            p.setPen(WARN)
            p.setFont(self._font(13))
            p.drawText(QRectF(20, content.bottom() - 40, content.width() - 40, 30), Qt.AlignmentFlag.AlignCenter, "⚠  " + self.notice[0])

    def _paint_chrome(self, p, W, H):
        # Close button (exit).
        self.close_rect = QRectF(W - 64, 18, 40, 40)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 30))
        p.drawEllipse(self.close_rect)
        p.setPen(QPen(FG, 2.5))
        c, d = self.close_rect.center(), 8
        p.drawLine(QPointF(c.x() - d, c.y() - d), QPointF(c.x() + d, c.y() + d))
        p.drawLine(QPointF(c.x() - d, c.y() + d), QPointF(c.x() + d, c.y() - d))
        # Status.
        lvl = self.engine.level_db
        p.setPen(MUTED)
        p.setFont(self._font(11))
        status = {"deck": "listening", "open": "listening", "system": "controlling your Mac"}.get(self.mode, self.mode)
        p.drawText(QRectF(24, 18, 600, 20), Qt.AlignmentFlag.AlignLeft,
                   f"EchoTouch  ·  {status}  ·  model {self.engine.clf.name}  ·  motion {max(0, lvl):4.1f} dB")
        dot = ACCENT if self.engine.status == "ready" else WARN
        p.setBrush(dot)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(14, 28), 4, 4)

    def closeEvent(self, e):
        if self.hud:
            self.hud.close()
        e.accept()
        QApplication.instance().quit()


class Hud(QWidget):
    """Small floating panel shown while gestures control macOS."""

    def __init__(self, stage: Stage):
        super().__init__(None, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.stage = stage
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.resize(440, 170)
        self.close_rect = QRectF()

    def show_corner(self):
        scr = QApplication.primaryScreen().availableGeometry()
        self.move(scr.right() - self.width() - 24, scr.bottom() - self.height() - 24)
        self.show()

    def paintEvent(self, _):
        s = self.stage
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        path = QPainterPath()
        path.addRoundedRect(r, 22, 22)
        p.fillPath(path, QColor(12, 16, 21, 235))
        p.setPen(QPen(QColor(255, 255, 255, 40), 1))
        p.drawPath(path)
        son = QRectF(r.x() + 14, r.y() + 44, 190, r.height() - 58)
        clip = QPainterPath()
        clip.addRoundedRect(son, 8, 8)
        p.save()
        p.setClipPath(clip)
        s._paint_sonar(p, son, n_cols=150)
        p.restore()
        p.setPen(FG)
        p.setFont(s._font(12, True))
        p.drawText(QRectF(r.x() + 16, r.y() + 12, 300, 22), Qt.AlignmentFlag.AlignLeft, "EchoTouch · controlling your Mac")
        t = s.toasts[-1] if s.toasts else None
        if s.pending_since:
            p.setPen(ACCENT)
            p.setFont(s._font(26, True))
            p.drawText(QRectF(son.right() + 10, son.y(), r.right() - son.right() - 20, 50), Qt.AlignmentFlag.AlignCenter, "•••")
        elif t:
            p.setPen(t.color)
            p.setFont(s._font(30, True))
            p.drawText(QRectF(son.right() + 10, son.y() - 4, r.right() - son.right() - 20, 46), Qt.AlignmentFlag.AlignCenter, t.text)
            p.setPen(FG)
            p.setFont(s._font(11))
            p.drawText(QRectF(son.right() + 10, son.y() + 42, r.right() - son.right() - 20, 40),
                       Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, t.sub)
        p.setPen(MUTED)
        p.setFont(s._font(10))
        p.drawText(QRectF(son.right() + 10, r.bottom() - 22, r.right() - son.right() - 20, 16), Qt.AlignmentFlag.AlignCenter,
                   "●● double tap or click: back")
        self.close_rect = QRectF(r.right() - 34, r.y() + 10, 24, 24)
        p.setPen(QPen(MUTED, 2))
        c, d = self.close_rect.center(), 5
        p.drawLine(QPointF(c.x() - d, c.y() - d), QPointF(c.x() + d, c.y() + d))
        p.drawLine(QPointF(c.x() - d, c.y() + d), QPointF(c.x() + d, c.y() - d))
        p.end()

    def mousePressEvent(self, e):
        if self.close_rect.contains(e.position()) or e.button() == Qt.MouseButton.RightButton:
            self.stage.close()
        else:
            self.stage.leave_system()
