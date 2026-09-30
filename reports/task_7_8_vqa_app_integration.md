# TASK 7.8 — PALIGEMMA VQA APP INTEGRATION

## A. Existing Application Architecture

The SatQuery AI application is built on a decoupled full-stack architecture:
- **Frontend**: React 18 + Vite + Tailwind CSS (`frontend/src/App.jsx`) communicating via Axios service (`frontend/src/services/api.js`) to backend endpoints.
- **Backend API**: FastAPI framework (`backend/app/main.py`) serving endpoints at `/api/v1`.
- **Agent Orchestrator Pipeline**: `Controller` (`backend/app/agent/controller.py`) receives requests and executes a 6-step agent flow:
  1. Input Validation (`InputValidator`)
  2. Context Construction (`AnalysisContext`)
  3. Intent & Modality Routing (`QueryRouter`)
  4. Specialist Tool Selection (`ToolRegistry`)
  5. Domain Tool Execution (`VQATool`)
  6. Evidence Aggregation (`EvidenceAggregator`)
- **VQA Specialist Subsystem**: `VQATool` (`backend/app/tools/vqa/tool.py`) wraps `VQAModelAdapter` (`backend/app/tools/vqa/model_adapter.py`) inheriting from `BaseRemoteSensingModel`.

---

## B. Integration Point

The integration connects the validated PaliGemma 2 3B VQA model into the existing application architecture through the exact single-image VQA route:

```
[React Frontend UI]
        │
        ▼ (POST /api/v1/analyze/upload)
[FastAPI analyze_with_upload]
        │
        ▼
[Agent Orchestrator Controller]
        │
        ▼ (Single image routed to task="vqa")
[VQATool]
        │
        ▼
[VQAModelAdapter]
        │
        ▼ (Singleton instance loaded once on startup)
[PaliGemmaVQAModel] -> google/paligemma2-3b-pt-224 (4-bit NF4 CUDA)
        │
        ▼
[Generated VQA Answer + Execution Metadata] -> React UI Rendering
```

---

## C. Files Modified

| File Path | Rationale for Modification |
|---|---|
| `backend/app/tools/vqa/model_adapter.py` | Implemented `PaliGemmaVQAModel` singleton engine loading `google/paligemma2-3b-pt-224` in 4-bit NF4 quantization on CUDA. Replaced mock model with real PaliGemma inference and prompt formatting (`<image>\nanswer en {question}`). |
| `backend/app/tools/vqa/tool.py` | Updated `VQATool` to capture and forward PaliGemma model metadata (`model`, `device`, `quantization`, `inference_time_ms`) in structured output and result metadata. |
| `backend/app/models/registry.py` | Auto-registered `VQAModelAdapter` under identifier `google/paligemma2-3b-pt-224` so model registry endpoints reflect real vision-language model state. |
| `backend/app/core/storage.py` | Updated `save_upload_file` to use `Path(filename).name` and ensure target parent directory creation to safely handle uploaded form files without path errors. |
| `frontend/src/App.jsx` | Connected single-image upload and query input for VQA capability mode to `/api/v1/analyze/upload`. Added real-time status indicators ("Analyzing image...", "VQA complete") and expandable inference metadata display. |

---

## D. PaliGemma Configuration

- **Model Identifier**: `google/paligemma2-3b-pt-224`
- **Quantization**: 4-bit NF4 (`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")`)
- **Device**: `cuda` (NVIDIA GTX 1650 4GB VRAM)
- **Prompt Format**: `<image>\nanswer en {question}`
- **Model Persistence**: Loaded **ONCE** as a singleton engine during backend startup and reused across all subsequent VQA requests.

---

## E. UI Flow

1. User opens the SatQuery AI web application at `http://localhost:5173`.
2. User selects the **Remote-Sensing VQA** preset or uploads a satellite RGB image.
3. User enters a natural-language query (e.g. `"Is there water visible in this image?"`).
4. User clicks **Ask SatQuery** / **Run Pipeline**.
5. UI displays status: `"Analyzing image... (PaliGemma 2 VQA running)"`.
6. Request is processed by FastAPI backend (`/api/v1/analyze/upload`) -> `QueryRouter` -> `VQATool` -> `PaliGemmaVQAModel`.
7. UI updates status to `"VQA complete"` and prominently displays the question, PaliGemma answer, and expandable execution metadata (`model`, `device`, `quantization`, `inference_time_ms`).

---

## F. Test Results

| Test | Image Type | Question | Answer | Inference Time | Status |
|---|---|---|---|---|---|
| **TEST 1** | Normal RGB Image (`normal_test_image.png`) | *"What is in this image?"* | `sun` | 7,353.60 ms | **PASS** |
| **TEST 2** | Satellite RS Image (`rs_test_image.png`) | *"Is there water visible in this image?"* | `yes` | 6,022.50 ms | **PASS** |
| **TEST 3** | Satellite RS Image (`rs_test_image.png`) | *"Is this a rural or urban area?"* | `rural` | 6,012.53 ms | **PASS** |

---

## G. Runtime Verification

The active participation of PaliGemma 2 in application inference was empirically confirmed via backend application logs and GPU execution monitoring:
1. **Startup Log Verification**:
   ```
   [PaliGemma] Loading model...
   Loading weights: 100%|##########| 727/727 [00:30<00:00, 23.98it/s]
   [PaliGemma] Model loaded successfully
   [PaliGemma] Device: cuda
   [PaliGemma] Quantization: 4-bit NF4
   ```
2. **Per-Request Log Trace**:
   ```
   [PaliGemma] VQA request received
   [PaliGemma] Question: What is in this image?
   [PaliGemma] Answer: sun
   [PaliGemma] Inference time: 7353.60 ms
   127.0.0.1 - "POST /api/v1/analyze/upload HTTP/1.1" 200 OK
   ```
3. **Hardware Execution Verification**:
   BitsAndBytes CUDA kernel warning (`UserWarning: inner dimension (4304) is not aligned for fast kernel with blocksize=64...`) was logged during PyTorch CUDA execution, confirming real 4-bit GPU tensor computations on NVIDIA GTX 1650.
4. **No Hardcoded Answers**: Answers (`sun`, `yes`, `rural`) were generated dynamically by PaliGemma conditional auto-regressive decoding.

---

## H. Problems Encountered

1. **Upload File Path Handling**: Initial form upload passed full filename path string (`data/test_assets/rs_test_image.png`), which caused `save_upload_file` to attempt writing to non-existent subdirectories inside `backend/data/uploads/`.
   - *Resolution*: Wrapped filename with `Path(filename).name` and added `file_path.parent.mkdir(parents=True, exist_ok=True)` in `backend/app/core/storage.py`.
2. **Environment Package Prerequisites**: `.venv-pali` contained PyTorch/CUDA and Transformers but lacked `fastapi` and `uvicorn`.
   - *Resolution*: Installed `backend/requirements.txt` into `.venv-pali` environment.

---

## I. Final Status

**PASS**: PaliGemma VQA is successfully accessible through the actual SatQuery application.

---

## J. Recommended NEXT TASK

Recommend progressing to **TASK 7.9 — CONTROLLED MULTISPECTRAL REPRESENTATION ABLATION FOR PALIGEMMA 2 VQA**:
Execute the controlled representation ablation experiment across Sentinel-2 multi-band patches (evaluating Natural RGB vs. False-Color Vegetation vs. SWIR Composites) using the newly connected PaliGemma VQA pipeline inside SatQuery.
