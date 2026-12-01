#!/bin/bash
# EchoTouch: start a recording session. Double-click this file.
# Everything needed (Python and all libraries) is inside this folder; nothing is downloaded.

DIR="$(cd "$(dirname "$0")" && pwd)"
clear
echo "EchoTouch"
echo "========="
echo

pause_and_exit() {
  echo
  read -n 1 -s -r -p "Press any key to close this window."
  echo
  exit "${1:-1}"
}

# Files that came via AirDrop or a download are marked "quarantined" by macOS, which would
# make it block the bundled Python one file at a time. Clear the mark on this folder only.
xattr -dr com.apple.quarantine "$DIR" 2>/dev/null

MACOS="$(sw_vers -productVersion)"
if [ "${MACOS%%.*}" -lt 12 ]; then
  echo "Sorry: this needs macOS 12 (Monterey) or newer. This Mac has macOS $MACOS."
  pause_and_exit 1
fi

ARCH="$(uname -m)"
# A Terminal running under Rosetta on Apple Silicon reports x86_64; use the native build anyway.
if [ "$(sysctl -in sysctl.proc_translated 2>/dev/null)" = "1" ]; then ARCH="arm64"; fi
PY="$DIR/runtime/$ARCH/python/bin/python3"
if [ ! -x "$PY" ]; then
  echo "Can't find the bundled Python for this Mac ($ARCH)."
  echo "Make sure you unzipped the whole kit, and run this file from inside the 'EchoTouch Kit' folder."
  pause_and_exit 1
fi

export ECHOTOUCH_DATA="$DIR/app/data"
export ECHOTOUCH_OUTBOX="$DIR/Recordings to send"
export PYTHONNOUSERSITE=1
mkdir -p "$ECHOTOUCH_DATA" "$ECHOTOUCH_OUTBOX"

echo "Starting… a full-screen window opens in a few seconds (the first start can take up to a minute)."
echo "If macOS asks whether Terminal may use the microphone, click Allow."
echo "Keep this Terminal window open while you record."
echo
cd "$DIR/app" || pause_and_exit 1
"$PY" -E -s -m echotouch.collect session "$@"
code=$?
echo
if [ $code -ne 0 ]; then
  echo "Something went wrong (code $code). Please take a screenshot of this window and send it over."
else
  echo "Finished. Your recordings are in the 'Recordings to send' folder:"
  echo "  $ECHOTOUCH_OUTBOX"
  [ -z "$ECHOTOUCH_TEST" ] && open "$ECHOTOUCH_OUTBOX" 2>/dev/null
fi
pause_and_exit $code
