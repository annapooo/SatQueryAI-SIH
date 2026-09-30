# SatQuery AI Backend Launch Script (PowerShell)
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host " Starting SatQuery AI Backend with CUDA (.venv-pali)    " -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

$pythonExe = ".\.venv-pali\Scripts\python.exe"
if (-Not (Test-Path $pythonExe)) {
    Write-Error "[ERROR] .venv-pali environment not found! Please ensure .venv-pali with PyTorch CUDA is installed."
    exit 1
}

& $pythonExe -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 --reload
