# TASK 7.8 — SATQUERY APPLICATION VQA INTEGRATION AUDIT

## 1. Application Architecture Summary

| Component | Description / Technology |
|---|---|
| **Frontend Framework** | React 18 + Vite + Tailwind CSS + Lucide Icons |
| **Frontend Entry Point** | `frontend/src/main.jsx` -> `frontend/src/App.jsx` |
| **API Client Service** | `frontend/src/services/api.js` (Axios -> `http://localhost:8000/api/v1`) |
| **Backend Framework** | FastAPI + Uvicorn |
| **Backend Entry Point** | `backend/app/main.py` |
| **Agent Controller** | `backend/app/agent/controller.py` (`Controller` / `Orchestrator`) |
| **Query Router** | `backend/app/agent/router.py` (`QueryRouter`) |
| **Tool Registry** | `backend/app/agent/registry.py` (`ToolRegistry`) |
| **Model Registry** | `backend/app/models/registry.py` (`ModelRegistry`) |
| **Model Base Class** | `backend/app/models/base.py` (`BaseRemoteSensingModel`) |
| **VQA Tool** | `backend/app/tools/vqa/tool.py` (`VQATool`) |
| **VQA Adapter** | `backend/app/tools/vqa/model_adapter.py` (`VQAModelAdapter`) |
| **VQA Mock Implementation** | `backend/app/tools/vqa/mock_model.py` (`MockVQAModel`) |
| **Streamlit Components** | None (pure FastAPI backend + React frontend architecture) |
| **Validated Environment** | `.venv-pali` (Python 3.10+, PyTorch with CUDA, `transformers`, `bitsandbytes` 4-bit NF4 quantization) |

---

## 2. Audit Findings Against 10 Criteria

1. **Frontend Entry Point**: `frontend/src/App.jsx` provides top navigation, status banners, capability preset selection, single/bi-temporal image upload inputs, natural query input, and pipeline execution trigger.
2. **Backend Entry Point**: `backend/app/main.py` mounts `/api/v1` routes with CORS middleware and lifespan management.
3. **Current Image Upload Flow**:
   - `/api/v1/analyze/upload` accepts `query` (Form field) and `files` (Multipart file list).
   - Saved locally via `app.core.storage.save_upload_file` into `backend/data/uploads/`.
   - `saved_paths` are passed to `agent.run(query=query, image_paths=saved_paths)`.
4. **Current Question/Query Input**: Handled via `query` string input in frontend UI and passed via request payload to backend `/api/v1/analyze` or `/api/v1/analyze/upload`.
5. **Current VQA Implementation**: `VQATool` in `backend/app/tools/vqa/tool.py` calls `VQAModelAdapter.predict(query, image_path)`, which currently uses synthetic `MockVQAModel`.
6. **Existing Model Adapters**: `VQAModelAdapter` inherits from `BaseRemoteSensingModel`. It serves as the single bridge between `VQATool` and vision-language models.
7. **Existing API Routes/Endpoints**:
   - `GET /api/v1/health`
   - `GET /api/v1/models`
   - `POST /api/v1/validate`
   - `POST /api/v1/analyze`
   - `POST /api/v1/analyze/upload`
8. **Existing Streamlit Components**: None. Architecture uses FastAPI + Vite React.
9. **Existing Dependency/Environment Configuration**: Validated under `.venv-pali` with PyTorch, CUDA, `transformers`, and `bitsandbytes` 4-bit NF4. Checkpoint available in HuggingFace hub cache (`google/paligemma2-3b-pt-224`).
10. **Application Launch Method**:
   - Backend: `uvicorn app.main:app --host 0.0.0.0 --port 8000` (using `.venv-pali`).
   - Frontend: `npm run dev` inside `frontend/` directory (serving at `http://localhost:5173`).

---

## 3. Integration Plan

To connect PaliGemma 2 VQA to the existing application with zero disruption:
1. **Adapter**: Replace `MockVQAModel` in `VQAModelAdapter` (`backend/app/tools/vqa/model_adapter.py`) with a singleton `PaliGemmaVQAModel` that loads `google/paligemma2-3b-pt-224` in 4-bit NF4 quantization on CUDA.
2. **Model Persistence**: Load the model **ONCE** on startup or first request, preserving the model instance across VQA requests.
3. **Prompt Format**: Format input prompt as `<image>\nanswer en {question}`.
4. **Tool Result Metadata**: Include model ID (`google/paligemma2-3b-pt-224`), device (`cuda`/`cpu`), quantization (`4-bit NF4`), and inference time (`inference_time_ms`).
5. **UI Connection**: Enable single-image VQA uploads in `frontend/src/App.jsx` so selecting VQA or uploading 1 image seamlessly triggers `/api/v1/analyze/upload` and displays status ("Analyzing image...", "VQA complete") and metadata expandable debug details.
