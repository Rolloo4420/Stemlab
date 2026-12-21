#!/bin/bash
# Starts StemLab on http://127.0.0.1:8765 (close this window or press Ctrl+C to stop).
cd "$(dirname "$0")" || exit 1
if [ ! -x ".venv/bin/python" ] || ! .venv/bin/python -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)' 2>/dev/null; then
  echo "Virtual environment missing or made with an unsupported Python. Run setup.command first (right-click > Open the first time)."
  read -r -p "Press Enter to close..." _
  exit 1
fi
echo "Starting StemLab on http://127.0.0.1:8765  (close this window to stop)"
export PYTORCH_ENABLE_MPS_FALLBACK=1
( sleep 2; open "http://127.0.0.1:8765" ) &
exec $(cat .venv/stemlab-arch 2>/dev/null) .venv/bin/python -m uvicorn app.server:app --host 127.0.0.1 --port 8765
