# SatQuery AI 🛰️

**SatQuery AI** is an agentic remote-sensing vision-language assistant designed for Earth Observation (EO) and geospatial intelligence. It accepts one or two satellite/remote-sensing images (Optical, SAR, Multitemporal) plus a natural-language query, determines the appropriate analysis workflow via an orchestrator agent, executes specialist tools, and returns an evidence-grounded answer, confidence score, visual evidence, and an observable execution trace.

---

## 🏛️ Architecture Overview

SatQuery AI does **not** rely on heavyweight agent frameworks (no LangChain or LangGraph). Instead, it implements a transparent, lightweight agentic orchestration pattern:

```
                      ┌──────────────────────┐
                      │ Natural Language     │
                      │ + Satellite Image(s) │
                      └──────────┬───────────┘
                                 │
                                 ▼
                      ┌──────────────────────┐
                      │   Input Validator    │
                      └──────────┬───────────┘
                                 │
                                 ▼
                      ┌──────────────────────┐
                      │     Query Router     │
                      └──────────┬───────────┘
                                 │
                                 ▼
                      ┌──────────────────────┐
                      │  Orchestrator Agent  │◄── Tool Registry
                      └──────────┬───────────┘
                                 │
          ┌──────────────────────┼──────────────────────┐
          │                      │                      │
          ▼                      ▼                      ▼
┌───────────────────┐  ┌───────────────────┐  ┌───────────────────┐
│ Remote-Sensing    │  │ Bi-Temporal       │  │ Optical + SAR     │
│ VQA Specialist    │  │ Change Detection  │  │ Specialist Tool   │
└─────────┬─────────┘  └─────────┬─────────┘  └─────────┬─────────┘
          │                      │                      │
          └──────────────────────┼──────────────────────┘
                                 │
                                 ▼
                      ┌──────────────────────┐
                      │  Evidence Aggregator │
                      └──────────┬───────────┘
                                 │
                                 ▼
                      ┌──────────────────────┐
                      │ Grounded Answer +    │
                      │ Visual Evidence +    │
                      │ Execution Trace      │
                      └──────────────────────┘
```

### Core Components:
- **Orchestrator**: Single orchestrator managing context, tool invocations, and step-by-step reasoning.
- **Query Router**: Classifies queries into task domains (VQA, Bi-temporal change detection, Optical+SAR analysis).
- **Input Validator**: Ensures image compatibility, spatial/spectral constraints, and query validity.
- **Analysis Context**: Structured state tracking inputs, intermediate features, tool outputs, and metadata.
- **Tool Registry**: Dynamic registry exposing specialized vision-language and geospatial tools.
- **Evidence Aggregator**: Combines numerical metrics, masks, bounding boxes, and textual reasoning into a final structured payload.
- **Execution Trace**: Real-time inspectable audit log of routing decisions, tool execution times, and confidence scores.

---

## 🚀 Quickstart Guide

### Prerequisites
- Python 3.10+ (tested on Python 3.11/3.12/3.13)
- Node.js 18+ and npm
- (Optional) Docker & Docker Compose

---

### Running with Docker Compose (Recommended)

```bash
# Build and run both backend and frontend
docker compose up --build
```

- Backend will be available at: `http://localhost:8000` (Docs at `http://localhost:8000/docs`)
- Frontend will be available at: `http://localhost:5173`

---

### Running Locally for Development

#### 1. Backend Setup

```bash
# Navigate to backend directory
cd backend

# Create and activate a virtual environment
python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the FastAPI development server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Health check verification:
```bash
curl http://localhost:8000/api/v1/health
```

#### 2. Frontend Setup

```bash
# Navigate to frontend directory
cd frontend

# Install dependencies
npm install

# Start Vite dev server
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## 🧪 Running Tests

```bash
cd backend
pytest tests/ -v
```

---

## 📁 Repository Structure

```text
satquery-ai/
├── README.md
├── .env.example
├── .gitignore
├── docker-compose.yml
│
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── pyproject.toml
│   │
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── api/
│   │   │   ├── routes/ (health, analyze, models, validate)
│   │   │   └── schemas/ (requests, responses)
│   │   ├── agent/ (controller, router, validator, registry, context, trace, aggregator)
│   │   ├── tools/ (base, common, vqa, change_detection, optical_sar)
│   │   ├── preprocessing/ (loader, geotiff, normalization, alignment, modality)
│   │   ├── models/ (registry, base, adaptation)
│   │   ├── core/ (config, logging, exceptions, storage)
│   │   └── utils/ (files, images, timing)
│   │
│   ├── tests/
│   ├── data/ (demo, uploads, outputs)
│   └── scripts/
│
└── frontend/
    ├── Dockerfile
    ├── package.json
    ├── vite.config.js
    ├── tailwind.config.js
    ├── postcss.config.js
    ├── index.html
    └── src/
        ├── main.jsx
        ├── App.jsx
        ├── styles/
        ├── pages/
        ├── components/
        ├── services/
        ├── hooks/
        └── utils/
```
