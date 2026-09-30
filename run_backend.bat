@echo off
echo ========================================================
echo  Starting SatQuery AI Backend with CUDA (.venv-pali)
echo ========================================================
if not exist ".venv-pali\Scripts\python.exe" (
    echo [ERROR] .venv-pali environment not found!
    echo Please ensure .venv-pali with PyTorch CUDA is installed.
    exit /b 1
)

.\.venv-pali\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 --reload
