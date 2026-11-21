"""Config loading. All tunables live in configs/*.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"


def load_yaml(name: str) -> dict:
    with open(CONFIG_DIR / name) as f:
        return yaml.safe_load(f)


@dataclass
class ToneConfig:
    fs: int
    blocksize: int
    probe_peak_dbfs: float
    fade_s: float
    left: list[int]
    right: list[int]
    highpass_hz: float | None
    save_subtype: str

    @property
    def all_tones(self) -> list[int]:
        return sorted(self.left + self.right)

    def validate(self) -> None:
        tones = self.all_tones
        if self.fs % 1000:
            raise ValueError("fs must be a multiple of 1000 Hz (baseband is decimated to 1 kHz)")
        if not tones:
            raise ValueError("no tones configured")
        if len(set(tones)) != len(tones):
            raise ValueError(f"duplicate tones: {tones}")
        bad = [t for t in tones if t % 500]
        if bad:
            raise ValueError(f"tones must be multiples of 500 Hz (demodulator nulls); bad: {bad}")
        if max(tones) >= self.fs / 2:
            raise ValueError("tone above Nyquist")
        if self.highpass_hz and self.highpass_hz >= min(tones) - 1000:
            raise ValueError("highpass_hz must be at least 1 kHz below the lowest tone")


def load_tones() -> ToneConfig:
    d = load_yaml("tones.yaml")
    cfg = ToneConfig(
        fs=int(d["fs"]),
        blocksize=int(d["blocksize"]),
        probe_peak_dbfs=float(d["probe_peak_dbfs"]),
        fade_s=float(d["fade_s"]),
        left=[int(t) for t in d["tones_hz"].get("left") or []],
        right=[int(t) for t in d["tones_hz"].get("right") or []],
        highpass_hz=d.get("highpass_hz"),
        save_subtype=d.get("save_subtype", "PCM_24"),
    )
    cfg.validate()
    return cfg


def load_gestures() -> dict:
    return load_yaml("gestures.yaml")


def load_collect() -> dict:
    return load_yaml("collect.yaml")


def data_root(collect_cfg: dict | None = None) -> Path:
    env = os.environ.get("ECHOTOUCH_DATA")
    if env:
        return Path(env).expanduser().resolve()
    cfg = collect_cfg or load_collect()
    p = Path(cfg.get("data_dir", "data"))
    return p if p.is_absolute() else ROOT / p
