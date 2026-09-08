Write-Host "Starting SatQuery AI Backend Development Server..." -ForegroundColor Cyan
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
