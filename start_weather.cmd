@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Create a Python 3.12 virtual environment in .venv and install requirements-app.txt.
    pause
    exit /b 1
)
set OMP_NUM_THREADS=2
set OPENBLAS_NUM_THREADS=2
set MKL_NUM_THREADS=2
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless=false
if errorlevel 1 pause
