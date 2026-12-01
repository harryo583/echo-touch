"""Run EchoTouch: `uv run python -m echotouch.runtime` (or double-click app/EchoTouch.command).

  --sim            no audio hardware: simulated speaker/mic (Shift+1…6 makes the simulated hand gesture)
  --windowed       a window instead of full screen
  --no-actions     don't touch macOS (volume, media keys, desktops)
  --threshold 0.45 minimum confidence before a gesture acts
  --photos DIR     pictures for the Photos card (default: ~/Pictures, ~/Desktop, ~/Downloads)
  --model DIR      model folder (default: models/latest; trained automatically if missing)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from echotouch.config import ROOT, load_collect, load_tones


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m echotouch.runtime", description="EchoTouch: gesture control with sound")
    ap.add_argument("--model", default=str(ROOT / "models" / "latest"))
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--no-actions", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--photos")
    ap.add_argument("--volume", type=int, default=60, help="system volume while running (restored on exit)")
    ap.add_argument("--in-device")
    ap.add_argument("--out-device")
    args = ap.parse_args(argv)

    model_dir = Path(args.model)
    if not (model_dir / "model.json").exists():
        print("No trained model yet: training one from data/ (about 5 minutes, once)…", flush=True)
        from echotouch.model.export import main as export_main

        model_dir = export_main([])

    from PyQt6.QtWidgets import QApplication

    from echotouch.collect import macos
    from echotouch.runtime.classifier import Classifier
    from echotouch.runtime.engine import Engine
    from echotouch.runtime.ui import Stage

    clf = Classifier(model_dir)
    print(f"model {clf.name}: trained on {clf.info['train_windows']} windows from {len(clf.info['train_people'])} people",
          flush=True)
    vol_before = None if args.sim else macos.get_volume()
    if not args.sim:
        macos.set_volume(args.volume, muted=False)
    engine = Engine(clf, load_tones(), load_collect(), sim=args.sim, in_device=args.in_device, out_device=args.out_device)
    app = QApplication.instance() or QApplication(sys.argv)
    stage = Stage(engine, threshold=args.threshold, photos_dir=Path(args.photos).expanduser() if args.photos else None,
                  system_actions=not args.no_actions and not args.sim, windowed=args.windowed)
    if args.windowed:
        stage.resize(1400, 860)
        stage.show()
    else:
        stage.showFullScreen()
    stage.raise_()
    stage.activateWindow()
    try:
        engine.start()
        code = app.exec()
    finally:
        engine.stop()
        if vol_before:
            macos.set_volume(vol_before["volume"], muted=vol_before["muted"])
    return code


if __name__ == "__main__":
    sys.exit(main())
