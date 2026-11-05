@echo off
cd /d "%~dp0"
echo Starting FloodVision...
call .\venv\Scripts\activate.bat
streamlit run app.py
pause
