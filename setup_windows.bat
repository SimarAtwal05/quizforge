@echo off
cd /d "%~dp0"
py -3.11 -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if not exist models\quizforge-adapter mkdir models\quizforge-adapter
if not exist outputs\generated mkdir outputs\generated
echo.
echo Setup complete.
echo Put the adapter files in models\quizforge-adapter before starting the backend.
pause
