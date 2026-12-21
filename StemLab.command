#!/bin/bash
# Starts StemLab on http://127.0.0.1:8765 (close this window or press Ctrl+C to stop).
cd "$(dirname "$0")" || exit 1
if [ -x ".cenv/bin/python" ] && [ "$(cat .cenv/stemlab-profile 2>/dev/null)" = "conda" ]; then
  # Apple Silicon on macOS 11: StemLab's private Miniforge environment made by setup.command
  RUNPY=".cenv/bin/python"; RUNARCH=""
  export PATH="$PWD/.cenv/bin:$PATH" PYTHONNOUSERSITE=1
elif [ -x ".venv/bin/python" ] && .venv/bin/python -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)' 2>/dev/null; then
  RUNPY=".venv/bin/python"; RUNARCH=$(cat .venv/stemlab-arch 2>/dev/null)
else
  echo "StemLab is not set up yet (or was set up with an unsupported Python). Run setup.command first (right-click > Open the first time)."
  read -r -p "Press Enter to close..." _
  exit 1
fi
echo "Starting StemLab on http://127.0.0.1:8765  (close this window to stop)"
export PYTORCH_ENABLE_MPS_FALLBACK=1   # harmless; macOS 11 has no MPS, StemLab then uses the CPU on its own
echo "First start can take up to a minute. The browser opens by itself when StemLab is ready."
( for i in $(seq 1 180); do
    if curl -s -o /dev/null http://127.0.0.1:8765/api/engines; then open "http://127.0.0.1:8765"; exit 0; fi
    sleep 1
  done
  echo "StemLab did not start within 3 minutes. Look for an error message above in this window." ) &
exec $RUNARCH $RUNPY -m uvicorn app.server:app --host 127.0.0.1 --port 8765
