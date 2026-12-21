@echo off
setlocal
cd /d "%~dp0"
echo === StemLab setup ===
set "PY="
for %%V in (3.13 3.12 3.14 3.11 3.10) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo.
  echo Python 3.10 - 3.14 was not found.
  echo Install it from https://www.python.org/downloads/ ^(any version from 3.10 to 3.14 works; 3.12 or 3.13 is recommended^).
  echo Tick "Add python.exe to PATH" in the installer, then run setup.bat again.
  pause
  exit /b 1
)
echo Using: & %PY% --version
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)" >nul 2>&1
  if errorlevel 1 (
    echo The existing .venv was made with an unsupported Python. Recreating it...
    rmdir /s /q ".venv"
  )
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  %PY% -m venv .venv
  if errorlevel 1 ( echo Failed to create venv & pause & exit /b 1 )
)
echo Installing packages ^(torch is large, this can take several minutes^)...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 ( echo.& echo Package install failed. Run setup.bat again if the internet dropped. Otherwise a package has no ready-made version for your Python: install Python 3.12 from https://www.python.org/downloads/windows/ ^(your other Python can stay^) and run setup.bat again. & pause & exit /b 1 )
echo Installing the optional AI add-ons ^(AI drum parts + RoFormer vocals^)...
".venv\Scripts\python.exe" -m pip install --only-binary=:all: --no-deps -r requirements-extras.txt
if errorlevel 1 ( echo.& echo NOTE: the optional add-ons did not install. StemLab still works; it uses the frequency-band drum split and standard vocals. Run setup.bat again with internet to retry. )
echo.
echo Setup complete. Start the app with StemLab.bat
pause
