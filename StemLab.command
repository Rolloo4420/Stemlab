#!/bin/bash
# Starts StemLab on http://127.0.0.1:8765 (close this window or press Ctrl+C to stop).
cd "$(dirname "$0")" || exit 1
if [ ! -x ".venv/bin/python" ]; then
  echo "Virtual environment not found. Run setup.command first (right-click > Open the first time)."
  read -r -p "Press Enter to close..." _
  exit 1
fi
echo "Starting StemLab on http://127.0.0.1:8765  (close this window to stop)"
export PYTORCH_ENABLE_MPS_FALLBACK=1
( sleep 2; open "http://127.0.0.1:8765" ) &
exec .venv/bin/python -m uvicorn app.server:app --host 127.0.0.1 --port 8765
