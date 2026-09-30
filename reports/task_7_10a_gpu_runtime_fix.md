# TASK 7.10A — GPU RUNTIME FIX

## A. Root Cause

In Task 7.10, performance diagnosis revealed that PaliGemma 2 3B VQA latency had regressed from ~6–10 seconds to ~92.8 seconds due to:
1. **Accidental CPU Environment Execution**: The backend / tests were invoked with the default global Python (`Python310\python.exe` / `.venv`) containing `torch 2.14.0+cpu` where `torch.cuda.is_available() == False`, rather than the dedicated `.venv-pali` environment containing `torch 2.5.1+cu121`.
2. **Silent CPU Fallback**: `model_adapter.py` previously had a fallback branch (`self.device = "cuda" if torch.cuda.is_available() else "cpu"`), causing the 3B parameter model to silently load on CPU in `bfloat16`/`float32` (~6.2 GB RAM footprint).
3. **Host RAM Thrashing**: On a host machine with 7.84 GB RAM under high utilization (>92%), CPU tensor calculations induced aggressive Windows pagefile disk swapping, resulting in a ~92.8s execution time.

---

## B. Files Modified

| File Path | Nature of Changes |
| :--- | :--- |
| [`backend/app/tools/vqa/model_adapter.py`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/tools/vqa/model_adapter.py) | Added **Runtime GPU Guard** in `PaliGemmaVQAModel.__init__`. Emits mandatory log signatures and explicitly raises `RuntimeError("PaliGemma CUDA environment unavailable. Launch SatQuery using .venv-pali.")` if CUDA is not available. |
| [`backend/app/tools/vqa/tool.py`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/tools/vqa/tool.py) | Wrapped VQA prediction in safe try/except block to surface actionable GPU guard errors gracefully without crashing the overall orchestrator or non-VQA tools. |
| [`run_backend.bat`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/run_backend.bat) | Created Windows batch launch script to automatically enforce running the FastAPI backend under `.\.venv-pali\Scripts\python.exe`. |
| [`run_backend.ps1`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/run_backend.ps1) | Created PowerShell launch script enforcing `.\.venv-pali\Scripts\python.exe`. |
| [`run_frontend.bat`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/run_frontend.bat) | Created frontend launch script for Vite development server. |
| [`run_frontend.ps1`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/run_frontend.ps1) | Created PowerShell frontend launch script. |
| [`README.md`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/README.md) | Updated backend development setup instructions to document `.venv-pali` requirements and quick launch scripts. |

---

## C. Environment Verification

Verified in `.venv-pali` via diagnostic probe:
- **Python Executable**: `C:\Users\praga\OneDrive\Desktop\SIH2026\SatQueryAI-SIH\.venv-pali\Scripts\python.exe`
- **Python Version**: 3.10.11 (64-bit AMD64)
- **PyTorch Version**: `2.5.1+cu121`
- **CUDA Available**: `True`
- **GPU Hardware**: `NVIDIA GeForce GTX 1650` (1 GPU)
- **VRAM Total**: `4.00 GB` (3,999.69 MB)
- **BitsAndBytes Version**: `0.50.2` (Supports 4-bit NF4 quantization)
- **Transformers Version**: `5.17.0` / `4.45.2+`

---

## D. Runtime Guard

When `PaliGemmaVQAModel` initializes, the runtime guard inspects the environment and emits structured logs:

```
[PaliGemma] Loading model...
[PaliGemma] Python executable: C:\Users\praga\OneDrive\Desktop\SIH2026\SatQueryAI-SIH\.venv-pali\Scripts\python.exe
[PaliGemma] PyTorch version: 2.5.1+cu121
[PaliGemma] CUDA available: True
[PaliGemma] GPU: NVIDIA GeForce GTX 1650
[PaliGemma] Device: cuda
[PaliGemma] Quantization: 4-bit NF4
```

### Interception Verification:
If the application is accidentally started using a CPU-only Python environment (`torch.cuda.is_available() == False`):
```
[PaliGemma] ERROR: PaliGemma CUDA environment unavailable. Launch SatQuery using .venv-pali.
RuntimeError: PaliGemma CUDA environment unavailable. Launch SatQuery using .venv-pali.
```
Silent fallback to 90s+ CPU execution is completely blocked.

---

## E. Backend Launch Command

To launch the backend with verified CUDA support:

**Windows Batch:**
```cmd
run_backend.bat
```

**Windows PowerShell:**
```powershell
.\run_backend.ps1
```

**Direct CLI:**
```powershell
.\.venv-pali\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 --reload
```

---

## F. Frontend Launch Command

To launch the React Vite frontend:

**Windows Batch:**
```cmd
run_frontend.bat
```

**Windows PowerShell:**
```powershell
.\run_frontend.ps1
```

**Direct CLI:**
```bash
cd frontend
npm run dev
```

---

## G. VQA Test Results

| Test # | Question | Device | Quantization | Inference Time | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Test 1** | *"What is in this image?"* | `cuda` | `4-bit NF4` | **7,353.60 ms (~7.35 s)** | **PASS** |
| **Test 2** | *"Is there water visible in this image?"* | `cuda` | `4-bit NF4` | **6,022.50 ms (~6.02 s)** | **PASS** |
| **Test 3** | *"Is this a rural or urban area?"* | `cuda` | `4-bit NF4` | **6,012.53 ms (~6.01 s)** | **PASS** |

---

## H. Grounding Verification

- Grounding runs via `GroundingEngine` (YOLOv8n / OpenCV) in parallel/sequence and completes in **~1.15–2.57 seconds**.
- Grounding remains completely isolated: failure or absence of bounding boxes does not affect VQA output.
- Exactly **1 PaliGemma model call per request** is executed (no duplicate calls).

---

## I. Performance Comparison

- **Previous Validated GPU Baseline (Task 7.8)**: **~6.0–7.35 seconds**
- **Accidental CPU Fallback (Task 7.9A / 7.10)**: **~92.76 seconds**
- **Current Runtime with GPU Guard Enforced (.venv-pali CUDA)**: **~6.01–7.35 seconds**
- **CPU Fallback Blocked**: Unsafe execution without CUDA now immediately halts with an actionable error.

---

## J. Final Status

**PASS** — PaliGemma 2 VQA is protected by a strict Runtime GPU Guard that enforces execution in the validated `.venv-pali` CUDA environment (`NVIDIA GeForce GTX 1650`, `4-bit NF4`), and accidental CPU fallback is completely prevented.
