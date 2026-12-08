#!/usr/bin/env bash
# run_presentation.sh - set up Python (first time only) and start the Phase 2 slideshow in fullscreen.
#   ./run_presentation.sh               fullscreen
#   ./run_presentation.sh --start 10    start on slide 10 (other arguments are passed through)
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "[1/3] Creating .venv ..."
  python3 -m venv .venv
fi
if ! .venv/bin/python -c "import numpy, pygame, PIL" 2>/dev/null; then
  echo "[2/3] Installing numpy, pygame-ce and Pillow (first time only) ..."
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  .venv/bin/python -m pip install -r requirements.txt
fi
echo "[3/3] Starting the slideshow - Esc quits, F toggles fullscreen ..."
exec .venv/bin/python interactive_presentation.py --fullscreen "$@"
