@echo off
setlocal
cd /d "%~dp0"
echo === StemLab setup ===
set "PY="
py -3 --version >nul 2>&1 && set "PY=py -3"
if not defined PY ( python --version >nul 2>&1 && set "PY=python" )
if not defined PY (
  echo Python 3.10 - 3.13 was not found. Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^) and run setup.bat again.
  pause
  exit /b 1
)
%PY% -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)"
if errorlevel 1 (
  echo Unsupported Python version. StemLab needs Python 3.10 - 3.13 ^(3.14 has no torch wheels yet^).
  %PY% --version
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  %PY% -m venv .venv
  if errorlevel 1 ( echo Failed to create venv & pause & exit /b 1 )
)
echo Installing packages ^(torch is large, this can take several minutes^)...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 ( echo Package install failed. & pause & exit /b 1 )
echo Installing the optional AI add-ons ^(AI drum parts + RoFormer vocals^)...
".venv\Scripts\python.exe" -m pip install --no-deps -r requirements-extras.txt
if errorlevel 1 ( echo.& echo NOTE: the optional add-ons did not install. StemLab still works; it uses the frequency-band drum split and standard vocals. Run setup.bat again with internet to retry. )
echo.
echo Setup complete. Start the app with StemLab.bat
pause
