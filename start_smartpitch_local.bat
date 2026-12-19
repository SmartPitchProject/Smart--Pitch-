@echo off
cd /d "%~dp0"
call D:\SmartPitchEnv\Scripts\activate.bat
if not exist "D:\SmartPitchTemp" mkdir "D:\SmartPitchTemp"
if not exist "D:\SmartPitchCache" mkdir "D:\SmartPitchCache"
if not exist "D:\SmartPitchCache\Ultralytics" mkdir "D:\SmartPitchCache\Ultralytics"
if not exist "D:\SmartPitchCache\torch" mkdir "D:\SmartPitchCache\torch"
if not exist "D:\SmartPitchCache\EasyOCR" mkdir "D:\SmartPitchCache\EasyOCR"
if not exist "D:\SmartPitchCache\matplotlib" mkdir "D:\SmartPitchCache\matplotlib"
set TEMP=D:\SmartPitchTemp
set TMP=D:\SmartPitchTemp
set PIP_CACHE_DIR=D:\SmartPitchCache
set YOLO_CONFIG_DIR=D:\SmartPitchCache\Ultralytics
set TORCH_HOME=D:\SmartPitchCache\torch
set EASYOCR_MODULE_PATH=D:\SmartPitchCache\EasyOCR
set MPLCONFIGDIR=D:\SmartPitchCache\matplotlib
python -m uvicorn website.local_app:app --host 127.0.0.1 --port 8000
pause
