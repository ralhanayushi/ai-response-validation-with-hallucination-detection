@echo off
echo Starting AI Response Validation System Backend...
cd /d "%~dp0"
python -m uvicorn backend.main:app --reload --reload-dir backend --host 0.0.0.0 --port 8000
pause
