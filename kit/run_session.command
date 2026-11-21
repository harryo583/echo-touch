#!/bin/bash
# EchoTouch session launcher. Double-click it (or: right-click → Open the first time).
cd "$(dirname "$0")" || exit 1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

echo "EchoTouch session"
echo "================="
if ! command -v uv >/dev/null 2>&1; then
  echo "First run: installing uv (a small Python tool manager, from astral.sh) into ~/.local/bin ..."
  if ! curl -LsSf https://astral.sh/uv/install.sh | sh; then
    echo; echo "Could not install uv. Check your internet connection and try again."
    read -n 1 -s -r -p "Press any key to close"; exit 1
  fi
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "Starting (the first run downloads Python and libraries, about 1-2 minutes) ..."
uv run --frozen --no-dev python -m echotouch.collect session "$@"
code=$?
echo
if [ $code -ne 0 ]; then
  echo "Something went wrong (exit code $code). Please send a screenshot of this window."
fi
echo "You can close this window."
read -n 1 -s -r -p "Press any key to close"
