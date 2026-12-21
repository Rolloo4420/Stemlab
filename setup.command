#!/bin/bash
# StemLab setup for macOS: creates .venv (or, on Apple Silicon with macOS 11, a private Miniforge .cenv) and installs ready-made packages only. Several minutes; torch is large.
# It never compiles anything, so it never needs Apple's "Command Line Developer Tools".
cd "$(dirname "$0")" || exit 1
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 SYSTEM_VERSION_COMPAT=0
pause() { read -r -p "Press Enter to close..." _; }
echo "=== StemLab setup ==="

# ---- 1. What kind of Mac is this? ----
MACVER=$(sw_vers -productVersion 2>/dev/null); MACMAJOR=${MACVER%%.*}
case "$MACMAJOR" in ''|*[!0-9]*) MACMAJOR=0;; esac
UNAME=$(uname -m)
HW_ARM=0; [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = "1" ] && HW_ARM=1
ROSETTA=0; [ "$(sysctl -n sysctl.proc_translated 2>/dev/null)" = "1" ] && ROSETTA=1
echo "macOS $MACVER, chip: $([ $HW_ARM = 1 ] && echo 'Apple Silicon' || echo 'Intel') (shell: $UNAME$([ $ROSETTA = 1 ] && echo ', running under Rosetta'))"

# Apple Silicon on macOS 11 (Big Sur): pip has no ready-made current libraries for it, so StemLab installs its own Python
# and libraries from conda-forge (Miniforge route, all inside this folder). STEMLAB_USE_CONDA=1 forces this route.
USE_CONDA=0
if [ "$HW_ARM" = 1 ] && [ "$MACMAJOR" -lt 12 ]; then USE_CONDA=1; fi
if [ "${STEMLAB_USE_CONDA:-0}" = 1 ]; then
  if [ "$HW_ARM" = 1 ]; then USE_CONDA=1; else echo "STEMLAB_USE_CONDA is only supported on Apple Silicon Macs; ignoring it."; fi
fi

if [ "$USE_CONDA" = 1 ]; then
  # ---- Miniforge route: no Python install needed, nothing outside this folder, no admin password, no developer tools ----
  MM_URL="${STEMLAB_MICROMAMBA_URL:-https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-osx-arm64}"
  export MAMBA_ROOT_PREFIX="$PWD/.mm-root" MAMBA_NO_BANNER=1 PYTHONNOUSERSITE=1
  conda_fail() {
    echo
    echo "================ StemLab could not finish installing ================"
    echo "Reason: $1"
    echo "What to do: check the internet connection and run setup.command again. It continues where it stopped."
    echo "Nothing was installed outside this StemLab folder. Do NOT install Apple's \"Command Line Developer Tools\"."
    echo "======================================================================"
    pause; exit 1
  }
  echo
  echo "This Mac (Apple Silicon, macOS $MACVER) is too old for the usual Python libraries, so StemLab will install its own"
  echo "private Python (Miniforge / conda-forge) inside this folder. You do not need to install Python yourself."
  echo "Download: about 0.4 GB; it needs about 3 GB of free disk space while installing (about 2 GB afterwards)."
  echo "Time: roughly 5 to 20 minutes depending on your internet. Please keep this window open."
  echo "(Updating macOS to 12 or newer would allow the lighter standard setup.)"
  echo
  if [ "$(cat .venv/stemlab-profile 2>/dev/null)" ]; then rm -rf .venv; fi
  mkdir -p .mm
  MM=".mm/micromamba"
  if ! [ -x "$MM" ] || ! "$MM" --version >/dev/null 2>&1; then
    echo "[1/4] Downloading the installer tool (micromamba, a single small file)..."
    rm -f "$MM.part"
    curl -fL --retry 3 --retry-delay 3 --progress-bar -o "$MM.part" "$MM_URL" || conda_fail "the installer tool could not be downloaded from github.com."
    chmod +x "$MM.part"; mv "$MM.part" "$MM"
    "$MM" --version >/dev/null 2>&1 || conda_fail "the downloaded installer tool does not run on this Mac."
  else
    echo "[1/4] Installer tool already present."
  fi
  echo "[2/4] Installing Python and the audio / AI libraries (about 0.4 GB download). This is the long step..."
  if [ -x ".cenv/bin/python" ]; then
    "$MM" install --no-rc -y -r "$PWD/.mm-root" -p "$PWD/.cenv" -f environment-mac11.yml || {
      echo "The existing .cenv could not be updated. Recreating it..."; rm -rf .cenv
      "$MM" create --no-rc -y -r "$PWD/.mm-root" -p "$PWD/.cenv" -f environment-mac11.yml || conda_fail "the libraries could not be downloaded or installed."; }
  else
    rm -rf .cenv
    "$MM" create --no-rc -y -r "$PWD/.mm-root" -p "$PWD/.cenv" -f environment-mac11.yml || conda_fail "the libraries could not be downloaded or installed."
  fi
  echo "[3/4] Installing the last few packages (demucs, AI add-ons)..."
  CPY=".cenv/bin/python"
  export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
  "$CPY" -m pip install --no-deps --only-binary=:all: -r requirements-conda-pip.txt || conda_fail "demucs could not be downloaded (internet problem?)."
  echo "[4/4] Checking the installation..."
  "$CPY" -c "import torch, torchaudio, librosa, soundfile, scipy, numba, fastapi, uvicorn, mido, demucs.pretrained, demucs.apply" \
    || conda_fail "the installed libraries do not load on this Mac."
  "$CPY" -c "import audio_separator" 2>/dev/null || echo "NOTE: the optional AI add-ons did not load. StemLab still works with the frequency-band drum split and standard vocals."
  echo conda > .cenv/stemlab-profile
  rm -rf .venv
  echo "Cleaning up downloaded package files..."
  "$MM" clean --no-rc -a -y -r "$PWD/.mm-root" >/dev/null 2>&1; rm -rf .mm-root/pkgs
  echo
  echo "Setup complete. Start the app with StemLab.command"
  pause
  exit 0
fi

# The standard route (pip) removes a private conda environment left from an earlier setup, so StemLab.command uses the right one.
rm -rf .cenv .mm .mm-root

ARCHCMD=""      # prefix used to run Python and pip
PROFILE=""      # arm = current libraries, intel = older pinned libraries (constraints-mac-intel.txt)
if [ "$HW_ARM" = 1 ]; then
  PROFILE=arm; ARCHCMD="arch -arm64"; PYMAX=12    # macOS 12: Python up to 3.12; 13: 3.13; 14+: 3.14
  [ "$MACMAJOR" -ge 13 ] && PYMAX=13
  [ "$MACMAJOR" -ge 14 ] && PYMAX=14
else
  PROFILE=intel; ARCHCMD=""; PYMAX=12
fi
[ "$PROFILE" = arm ] && WANT_ARCH=arm64 || WANT_ARCH=x86_64
if [ "$PROFILE" = arm ]; then PYORDER="13 12 14 11 10"; else PYORDER="12 11 10"; fi
echo "Python versions that work on this Mac: 3.10 to 3.$PYMAX"

# ---- 2. Find a suitable Python ----
PY=""
PYTEST="import sys,platform; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,$PYMAX) and platform.machine()=='$WANT_ARCH' else 1)"
for v in $PYORDER; do
  [ "$v" -gt "$PYMAX" ] && continue
  for c in "python3.$v" "/Library/Frameworks/Python.framework/Versions/3.$v/bin/python3.$v" "/opt/homebrew/bin/python3.$v" "/usr/local/bin/python3.$v"; do
    if command -v "$c" >/dev/null 2>&1 && $ARCHCMD "$c" -c "$PYTEST" 2>/dev/null; then PY=$(command -v "$c"); break 2; fi
  done
done
if [ -z "$PY" ]; then
  echo
  echo "No suitable Python was found on this Mac."
  if [ "$PROFILE" = arm ]; then
    echo "This Mac (macOS $MACVER, Apple Silicon) needs Python 3.10 to 3.$PYMAX. Python 3.12 is the safest choice."
  else
    echo "This Mac needs Python 3.10, 3.11 or 3.12 (3.12 is best). Python 3.13 and 3.14 do NOT work on this Mac because PyTorch has no version for them."
  fi
  echo "Install it: open https://www.python.org/downloads/macos/ , find the newest Python 3.12.x, and download \"macOS 64-bit universal2 installer\"."
  echo "You can keep your other Python installed; two Pythons can live side by side. Then run \"Install Certificates.command\""
  echo "(Applications > Python 3.12) and run setup.command again."
  echo "Do NOT install Apple's \"Command Line Developer Tools\"; StemLab does not need them. If macOS offers them, press Stop."
  pause; exit 1
fi
echo "Using $($ARCHCMD "$PY" --version) at $PY"

# ---- 3. Virtual environment ----
if [ -x ".venv/bin/python" ]; then
  if [ "$(cat .venv/stemlab-profile 2>/dev/null)" != "$PROFILE" ] || ! $ARCHCMD .venv/bin/python -c "$PYTEST" 2>/dev/null; then
    echo "The existing .venv does not fit this Mac. Recreating it..."
    rm -rf .venv
  fi
fi
if [ ! -x ".venv/bin/python" ]; then
  echo "Creating virtual environment..."
  $ARCHCMD "$PY" -m venv .venv || { echo "Failed to create the virtual environment."; pause; exit 1; }
fi
echo "$PROFILE" > .venv/stemlab-profile
echo "$ARCHCMD" > .venv/stemlab-arch
VPY() { $ARCHCMD .venv/bin/python "$@"; }

# ---- 4. Install binary packages only ----
fail_msg() {
  echo
  echo "================ StemLab could not finish installing ================"
  echo "Reason: a needed package has no ready-made version for this Mac (macOS $MACVER, $WANT_ARCH, Python $(VPY -c 'import sys;print("%d.%d"%sys.version_info[:2])'))"
  echo "        or the internet connection dropped. Scroll up for the package name."
  echo "What to do:"
  if [ "$PROFILE" = arm ]; then
    echo "  1. If the internet dropped, just run setup.command again."
    echo "  2. Otherwise install Python 3.12 (macOS universal2 installer) from https://www.python.org/downloads/macos/ and run setup.command again."
    echo "     Your other Python can stay installed."
  else
    echo "  1. If the internet dropped, just run setup.command again."
    echo "  2. Otherwise install Python 3.12 (macOS universal2 installer) from https://www.python.org/downloads/macos/ and run setup.command again."
    echo "     Python 3.13 / 3.14 will not work on this Mac. Your other Python can stay installed."
  fi
  echo "Do NOT install Apple's \"Command Line Developer Tools\" (a 30+ hour download that StemLab does not need). If macOS offers them, press Stop."
  echo "======================================================================"
}
echo "Installing packages (this can take several minutes)..."
VPY -m pip install --upgrade pip
if [ "$PROFILE" = intel ]; then
  # demucs 4.0.1 has no wheel (it is pure Python, nothing is compiled), so it is the one allowed source install.
  PIPARGS=(--only-binary=:all: --no-binary=demucs -c constraints-mac-intel.txt)
else
  PIPARGS=(--only-binary=:all:)
fi
if ! VPY -m pip install "${PIPARGS[@]}" -r requirements.txt; then fail_msg; pause; exit 1; fi
echo "Installing the optional AI add-ons (AI drum parts + RoFormer vocals)..."
if ! VPY -m pip install --only-binary=:all: --no-deps -r requirements-extras.txt; then
  echo
  echo "NOTE: the optional add-ons did not install. StemLab still works; it uses the frequency-band drum split and standard vocals."
  echo "Run setup.command again with internet to retry."
fi
echo
echo "Setup complete. Start the app with StemLab.command"
pause
