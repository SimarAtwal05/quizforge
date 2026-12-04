@echo off
cd /d "%~dp0"
call .venv\Scripts\activate
set ADAPTER_PATH=models/quizforge-adapter
set OUTPUT_DIR=outputs/generated
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
