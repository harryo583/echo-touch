"""Build the self-contained friends kit: `python -m echotouch.collect bundle`.

Output: dist/EchoTouch-Kit-<date>.zip, which unzips to

  EchoTouch Kit/
    Start EchoTouch.command     double-click: picks the runtime for this Mac and starts the session
    READ ME FIRST.html          step-by-step instructions (opens in the browser)
    Recordings to send/         every finished session's zip lands here
    app/                        echotouch code + configs (+ data/ once recording starts)
    runtime/arm64/python/       standalone CPython + all libraries, Apple Silicon
    runtime/x86_64/python/      the same for Intel Macs

Nothing is downloaded on the friend's laptop: no Python, uv, pip or internet needed.
Building needs `uv` and internet on *your* machine (it downloads the standalone Pythons
and the locked wheels once).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from echotouch.config import ROOT

KIT_NAME = "EchoTouch Kit"
PY_VERSION = "3.12"
MIN_MACOS = "12.0"  # Qt 6.8 LTS floor
ARCHS = {"arm64": ("aarch64", "aarch64-apple-darwin"), "x86_64": ("x86_64", "x86_64-apple-darwin")}
# Only needed for keystroke logging in `free` (not used in sessions); pyobjc is large.
EXCLUDE_REQ = re.compile(r"^(pynput|pyobjc|evdev|python-xlib|six)\b", re.I)

# Python stdlib parts the app never uses.
PY_PRUNE = [
    "include", "share", "lib/pkgconfig", "lib/itcl*", "lib/tcl*", "lib/tk*", "lib/thread*",
    "lib/libtcl*", "lib/libtk*",
]
PY_STDLIB_PRUNE = [
    "test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3", "pydoc_data",
    f"config-{PY_VERSION}-darwin", "lib-dynload/_tkinter*", "site-packages/pip", "site-packages/pip-*",
]
# Qt: the app imports QtCore/QtGui/QtWidgets only; drop every other module and its framework.
QT_KEEP_MODULES = {"QtCore", "QtGui", "QtWidgets", "sip"}
QT_PLUGIN_KEEP = {"platforms", "styles", "imageformats", "iconengines"}


def _run(cmd: list, **kw) -> subprocess.CompletedProcess:
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def stage_app(dest: Path) -> None:
    """Copy the code and configs (no tests, no data, no caches)."""
    dest.mkdir(parents=True, exist_ok=True)
    for p in sorted(ROOT.glob("echotouch/**/*.py")):
        if "__pycache__" in p.parts:
            continue
        out = dest / p.relative_to(ROOT)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)
    for p in sorted(ROOT.glob("configs/*.yaml")):
        out = dest / p.relative_to(ROOT)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)


def _requirements(uv: str, path: Path) -> list[str]:
    r = subprocess.run(
        [uv, "export", "--frozen", "--no-dev", "--no-hashes", "--no-emit-project", "--no-header"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip() and not ln.lstrip().startswith(("#", "-"))]
    keep = [ln for ln in lines if not EXCLUDE_REQ.match(ln)]
    path.write_text("\n".join(keep) + "\n")
    return keep


def _install_python(uv: str, arch: str, pyroot: Path) -> Path:
    pbs = ARCHS[arch][0]
    _run([uv, "python", "install", f"cpython-{PY_VERSION}-macos-{pbs}-none", "--install-dir", pyroot, "--no-bin"])
    cands = [
        d for d in pyroot.glob(f"cpython-{PY_VERSION}.*-macos-{pbs}-none") if d.is_dir() and not d.is_symlink()
    ]
    if not cands:
        raise RuntimeError(f"standalone Python for {arch} not found in {pyroot}")
    return max(cands, key=lambda d: [int(x) for x in d.name.split("-")[1].split(".")])


def _rm(paths) -> int:
    n = 0
    for p in paths:
        if p.is_symlink() or p.is_file():
            n += p.lstat().st_size
            p.unlink()
        elif p.is_dir():
            n += sum(f.lstat().st_size for f in p.rglob("*") if f.is_file() or f.is_symlink())
            shutil.rmtree(p)
    return n


def prune(pyhome: Path) -> int:
    """Remove what the app never loads. Returns bytes freed."""
    freed = 0
    for pat in PY_PRUNE:
        freed += _rm(list(pyhome.glob(pat)))
    std = pyhome / "lib" / f"python{PY_VERSION}"
    for pat in PY_STDLIB_PRUNE:
        freed += _rm(list(std.glob(pat)))
    site = std / "site-packages"
    qt = site / "PyQt6"
    if qt.exists():
        # PyQt6 extension modules we don't import (QtQml.abi3.so, QtMultimedia.abi3.so, …) and their stubs.
        for f in list(qt.glob("Qt*.abi3.so")) + list(qt.glob("Qt*.pyi")):
            if f.name.split(".")[0] not in QT_KEEP_MODULES:
                freed += _rm([f])
        freed += _rm([qt / "uic", qt / "lupdate", qt / "bindings"])
        q6 = qt / "Qt6"
        freed += _rm([q6 / "qml", q6 / "translations"])
        freed += _rm([d for d in (q6 / "plugins").glob("*") if d.name not in QT_PLUGIN_KEEP])
        # Frameworks: keep only the dependency closure of the kept modules and plugins.
        lib = q6 / "lib"
        roots = [f for f in qt.glob("Qt*.abi3.so")] + list((q6 / "plugins").rglob("*.dylib"))
        needed = _framework_closure(roots, lib)
        freed += _rm([d for d in lib.glob("*.framework") if d.name.removesuffix(".framework") not in needed])
    freed += _rm(list(pyhome.rglob("__pycache__")))
    freed += _rm(list(site.glob("*/tests")) + list(site.glob("*/*/tests")))
    return freed


def _framework_closure(roots: list[Path], lib: Path) -> set[str]:
    """Qt framework names reachable (via `otool -L`) from the given binaries."""
    pat = re.compile(r"@rpath/(Qt\w+)\.framework")
    need: set[str] = set()
    todo = list(roots)
    while todo:
        b = todo.pop()
        out = subprocess.run(["otool", "-L", str(b)], capture_output=True, text=True).stdout
        for name in pat.findall(out):
            if name not in need:
                need.add(name)
                # Wheels can't hold symlinks, so the binary lives under Versions/<v>/ only.
                todo += [p for p in (lib / f"{name}.framework").glob(f"**/{name}") if p.is_file()]
    return need


SMOKE = r"""
import os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy, scipy.signal, sounddevice, soundfile, yaml
from PyQt6.QtWidgets import QApplication, QLabel
app = QApplication([])
w = QLabel("ok"); w.show(); app.processEvents()
import echotouch.collect.wizard, echotouch.collect.cli
print("SMOKE OK", sys.version.split()[0], os.uname().machine, sounddevice.get_portaudio_version()[1])
"""


def _can_run(arch: str) -> bool:
    host = os.uname().machine
    if arch == host:
        return True
    if arch == "x86_64" and host == "arm64":
        return subprocess.run(["arch", "-x86_64", "/usr/bin/true"], capture_output=True).returncode == 0
    return False


def smoke_test(kitdir: Path, arch: str) -> None:
    py = kitdir / "runtime" / arch / "python" / "bin" / "python3"
    cmd = [str(py), "-E", "-s", "-c", SMOKE]
    if arch != os.uname().machine:
        cmd = ["arch", f"-{arch}"] + cmd
    r = subprocess.run(cmd, cwd=kitdir / "app", capture_output=True, text=True, timeout=300)
    if "SMOKE OK" not in r.stdout:
        raise RuntimeError(f"smoke test failed for {arch}:\n{r.stdout}\n{r.stderr}")
    print(f"  {r.stdout.strip()}", flush=True)


def build_kit(out: Path | None = None, archs=("arm64", "x86_64"), verify: bool = True) -> Path:
    if sys.platform != "darwin":
        raise RuntimeError("build the kit on a Mac (it uses ditto/otool)")
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv not found on PATH")
    dist = ROOT / "dist"
    build = dist / "build"
    if build.exists():
        shutil.rmtree(build)
    kitdir = build / KIT_NAME
    print("Staging app…", flush=True)
    stage_app(kitdir / "app")
    for name in ("Start EchoTouch.command", "READ ME FIRST.html"):
        shutil.copy2(ROOT / "kit" / name, kitdir / name)
    (kitdir / "Start EchoTouch.command").chmod(0o755)
    (kitdir / "Recordings to send").mkdir()
    (kitdir / "Recordings to send" / ".keep").write_text("")
    req = build / "requirements.txt"
    reqs = _requirements(uv, req)
    print(f"Requirements ({len(reqs)}): {', '.join(r.split('==')[0] for r in reqs)}", flush=True)
    for arch in archs:
        print(f"Runtime {arch}…", flush=True)
        src = _install_python(uv, arch, build / "py")
        home = kitdir / "runtime" / arch / "python"
        shutil.copytree(src, home, symlinks=True)
        site = home / "lib" / f"python{PY_VERSION}" / "site-packages"
        env = {**os.environ, "MACOSX_DEPLOYMENT_TARGET": MIN_MACOS}
        _run(
            [uv, "pip", "install", "--quiet", "--target", site, "--python-platform", ARCHS[arch][1],
             "--python-version", PY_VERSION, "--only-binary", ":all:", "--no-cache", "-r", req],
            env=env,
        )
        freed = prune(home)
        print(f"  pruned {freed / 1e6:.0f} MB; runtime is {_size(home) / 1e6:.0f} MB", flush=True)
    if verify:
        for arch in archs:
            if _can_run(arch):
                smoke_test(kitdir, arch)
            else:
                print(f"  (can't run {arch} binaries here; skipped its smoke test)", flush=True)
        for d in (kitdir / "app").rglob("__pycache__"):  # don't ship caches the smoke test wrote
            shutil.rmtree(d)
        for d in (kitdir / "runtime").rglob("__pycache__"):
            shutil.rmtree(d)
    out = Path(out or dist / f"EchoTouch-Kit-{datetime.now().strftime('%Y%m%d')}.zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    print("Zipping…", flush=True)
    # ditto makes the zip Finder/Archive Utility expect, keeping symlinks and permissions.
    _run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", kitdir, out])
    return out


def _size(p: Path) -> int:
    return sum(f.lstat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())
