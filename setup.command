#!/bin/bash
# StemLab setup for macOS: creates .venv and installs the packages (several minutes, torch is large).
cd "$(dirname "$0")" || exit 1
echo "=== StemLab setup ==="
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo
  echo "Python 3.10 - 3.13 was not found."
  echo "Install it from https://www.python.org/downloads/macos/ (the universal installer), then run setup.command again."
  echo "(Python 3.14 is too new: torch has no wheels for it yet.)"
  read -r -p "Press Enter to close..." _
  exit 1
fi
echo "Using $($PY --version) at $(command -v $PY)"
if [ ! -x ".venv/bin/python" ]; then
  echo "Creating virtual environment..."
  "$PY" -m venv .venv || { echo "Failed to create the virtual environment."; read -r -p "Press Enter to close..." _; exit 1; }
fi
echo "Installing packages (this can take several minutes)..."
.venv/bin/python -m pip install --upgrade pip
if ! .venv/bin/python -m pip install -r requirements.txt; then
  echo "Package install failed. Check your internet connection and run setup.command again."
  read -r -p "Press Enter to close..." _
  exit 1
fi
echo "Installing the optional AI add-ons (AI drum parts + RoFormer vocals)..."
if ! .venv/bin/python -m pip install --no-deps -r requirements-extras.txt; then
  echo
  echo "NOTE: the optional add-ons did not install. StemLab still works; it uses the frequency-band drum split and standard vocals."
  echo "Run setup.command again with internet to retry."
fi
echo
echo "Setup complete. Start the app with StemLab.command"
read -r -p "Press Enter to close..." _
