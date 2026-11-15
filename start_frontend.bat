@echo off
echo Starting AI Response Validation System Frontend (Streamlit)...
cd /d "%~dp0"
python -m streamlit run frontend/app.py
pause
