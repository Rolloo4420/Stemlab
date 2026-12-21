#!/bin/bash
# StemLab setup for macOS: creates .venv and installs ready-made (binary) packages only. Several minutes; torch is large.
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

ARCHCMD=""      # prefix used to run Python and pip
PROFILE=""      # arm = current libraries, intel = older pinned libraries (constraints-mac-intel.txt)
if [ "$HW_ARM" = 1 ] && [ "$MACMAJOR" -ge 12 ]; then
  PROFILE=arm; ARCHCMD="arch -arm64"; PYMAX=12    # macOS 12: Python up to 3.12; 13: 3.13; 14+: 3.14
  [ "$MACMAJOR" -ge 13 ] && PYMAX=13
  [ "$MACMAJOR" -ge 14 ] && PYMAX=14
elif [ "$HW_ARM" = 1 ]; then
  # Apple Silicon on macOS 11: the current libraries have no ready-made files for it, so use the Intel build through Rosetta.
  PROFILE=intel; ARCHCMD="arch -x86_64"; PYMAX=12
  echo "Note: macOS 11 on Apple Silicon is too old for the newest libraries. StemLab will use the Intel versions (through Rosetta)."
  echo "      Updating macOS to 12 or newer (Apple menu > System Settings > Software Update) is the better fix."
  if ! arch -x86_64 /usr/bin/true 2>/dev/null; then
    echo; echo "Rosetta is not installed. Run this once in Terminal, then run setup.command again:"
    echo "    softwareupdate --install-rosetta --agree-to-license"
    echo "(or update macOS to 12 or newer)."; pause; exit 1
  fi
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
