#!/bin/bash
# Double-click to start EchoTouch (full screen). Quit: click ✕ (top right), right-click, or Esc.
# Extra options pass through, e.g.:  ./EchoTouch.command --windowed   or   --sim   or   --photos ~/Pictures/Trip
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed: https://docs.astral.sh/uv/"; read -n 1 -s -r -p "Press any key"; exit 1
fi
uv sync --quiet --group ml || { read -n 1 -s -r -p "Setup failed. Press any key"; exit 1; }
caffeinate -i uv run python -m echotouch.runtime "$@"
