@echo off
cd /d "%~dp0"
call .venv\Scripts\activate
set API_URL=http://127.0.0.1:8000
python -m streamlit run app/streamlit_app.py
pause
