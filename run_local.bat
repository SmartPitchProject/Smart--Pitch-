@echo off
cd /d "%~dp0"
call D:\SmartPitchEnv\Scripts\activate.bat
set TEMP=D:\SmartPitchTemp
set TMP=D:\SmartPitchTemp
set PIP_CACHE_DIR=D:\SmartPitchCache
python -m uvicorn website.local_app:app --host 127.0.0.1 --port 8000
pause
