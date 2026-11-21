"""Small macOS helpers: output volume, machine model, and audio-route sanity checks.
Every function fails soft (returns None / empty) on other platforms or on error."""

from __future__ import annotations

import platform
import subprocess


def _run(cmd: list[str]) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def is_mac() -> bool:
    return platform.system() == "Darwin"


def get_volume() -> dict | None:
    """{'volume': 0-100, 'muted': bool} for the current output, or None."""
    if not is_mac():
        return None
    out = _run(["osascript", "-e", "get volume settings"])
    if not out:
        return None
    vals = dict(kv.strip().split(":", 1) for kv in out.split(",") if ":" in kv)
    try:
        return {"volume": int(vals["output volume"]), "muted": vals["output muted"].strip() == "true"}
    except (KeyError, ValueError):
        return None


def set_volume(level: int, muted: bool = False) -> bool:
    if not is_mac():
        return False
    script = f"set volume output volume {int(level)}" + (" with output muted" if muted else " without output muted")
    return _run(["osascript", "-e", script]) is not None


def machine_info() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine()}
    if is_mac():
        info["mac_model"] = _run(["sysctl", "-n", "hw.model"])
        info["macos"] = platform.mac_ver()[0]
    return info


def route_warnings(in_name: str, out_name: str) -> list[str]:
    """Warn when the audio route is not the laptop's own speakers and mic."""
    w = []
    o, i = out_name.lower(), in_name.lower()
    if not any(k in o for k in ("macbook", "built-in", "speaker")):
        w.append(f"Sound output is '{out_name}'. Switch to the laptop's own speakers (no headphones/Bluetooth/monitor).")
    if not any(k in i for k in ("macbook", "built-in", "microphone")) or "airpods" in i:
        w.append(f"Microphone is '{in_name}'. Switch to the laptop's own microphone.")
    return w
