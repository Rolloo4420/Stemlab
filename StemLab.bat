@echo off
setlocal
cd /d "%~dp0"
set "OKV=1"
if exist ".venv\Scripts\python.exe" ".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)" >nul 2>&1 || set "OKV="
if not exist ".venv\Scripts\python.exe" set "OKV="
if not defined OKV (
  echo Virtual environment missing or made with an unsupported Python. Run setup.bat first.
  pause
  exit /b 1
)
echo Starting StemLab on http://127.0.0.1:8765  ^(close this window to stop^)
echo First start can take up to a minute. The browser opens by itself when StemLab is ready.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 180;$i++){try{Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:8765/api/engines ^| Out-Null; Start-Process http://127.0.0.1:8765; break}catch{Start-Sleep 1}}"
".venv\Scripts\python.exe" -m uvicorn app.server:app --host 127.0.0.1 --port 8765
pause
