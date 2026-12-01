"""macOS actions triggered by gestures.

Volume uses AppleScript (no permission needed). Media keys and desktop switching post
keyboard events, which macOS only allows after you grant the app running this (Terminal /
VS Code) "Accessibility" in System Settings → Privacy & Security. Each function returns
(ok, message) so the UI can say exactly what happened.
"""

from __future__ import annotations

import subprocess
import threading

from echotouch.collect import macos

NX_KEYTYPE = {"play": 16, "next": 17, "previous": 18}


def _osa(script: str) -> tuple[bool, str]:
    try:
        r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=3)
        return r.returncode == 0, (r.stderr or r.stdout).strip()
    except Exception as e:  # noqa: BLE001
        return False, str(e)


def volume_step(delta: int) -> tuple[bool, str]:
    v = macos.get_volume()
    if v is None:
        return False, "volume unavailable"
    new = max(0, min(100, v["volume"] + delta))
    ok = macos.set_volume(new, muted=False)
    return ok, f"volume {new}%"


def set_volume(level: int) -> tuple[bool, str]:
    ok = macos.set_volume(int(level), muted=False)
    return ok, f"volume {level}%"


def get_volume() -> int | None:
    v = macos.get_volume()
    return v["volume"] if v else None


def _media_key(key: int) -> tuple[bool, str]:
    try:
        import Quartz
        from AppKit import NSEvent

        for down in (True, False):
            flag = 0xA if down else 0xB
            ev = NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
                14, (0, 0), flag << 8, 0, 0, None, 8, (key << 16) | (flag << 8), -1)
            Quartz.CGEventPost(0, ev.CGEvent())
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, f"media key failed ({e.__class__.__name__}); grant Accessibility to your terminal"


def play_pause() -> tuple[bool, str]:
    return _media_key(NX_KEYTYPE["play"])


def next_track() -> tuple[bool, str]:
    return _media_key(NX_KEYTYPE["next"])


def previous_track() -> tuple[bool, str]:
    return _media_key(NX_KEYTYPE["previous"])


def _keystroke(code: int, modifier: str = "control down") -> tuple[bool, str]:
    ok, msg = _osa(f'tell application "System Events" to key code {code} using {modifier}')
    if not ok and ("not allowed" in msg or "1002" in msg or "assistive" in msg.lower()):
        msg = "needs Accessibility permission for your terminal (System Settings → Privacy & Security)"
    return ok, msg


def desktop_left() -> tuple[bool, str]:
    return _keystroke(123)   # ⌃←


def desktop_right() -> tuple[bool, str]:
    return _keystroke(124)   # ⌃→


def mission_control() -> tuple[bool, str]:
    return _keystroke(126)   # ⌃↑


def run_async(fn, callback=None, *args) -> None:
    """Run an action off the UI thread (AppleScript can take ~100 ms)."""
    def work():
        res = fn(*args)
        if callback:
            callback(res)
    threading.Thread(target=work, daemon=True).start()
