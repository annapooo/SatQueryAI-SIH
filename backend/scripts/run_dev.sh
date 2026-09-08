#!/usr/bin/env bash
echo "Starting SatQuery AI Backend Development Server..."
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
