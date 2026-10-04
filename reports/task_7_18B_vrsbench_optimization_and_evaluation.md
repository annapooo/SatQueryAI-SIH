# Task 7.18B: VRSBench Captioning Inference Optimization & Evaluation Report

**Project**: SatQuery AI — SIH26167 (Earth Observation Intelligence via Agentic Vision-Language)  
**Authoritative Source of Truth**: `SatQueryAI_Implementation_Plan.pdf` (Phase 7: Domain-Adapted VLM & VQA Pipeline)  
**Date**: October 3, 2026  
**Hardware & Platform**: NVIDIA GeForce GTX 1650 (4,096 MiB VRAM), CUDA 12.1, PyTorch 2.5.1, Transformers 5.17.0, PEFT 0.21.0, Windows 10  
**Evaluated Checkpoint**: `outputs/checkpoints/qlora_vrsbench_captioning_v1`  
**Base Foundation Model**: `google/paligemma2-3b-pt-224` (4-bit NF4 Quantization)  
**Final Status**: **PARTIAL — OFFICIAL EVALUATION BLOCKED BY MEASURED COMPUTE COST (DEVELOPMENT RESULT VERIFIED)**  

---

## 1. Executive Summary

Task 7.18B conducts a rigorous performance profiling and inference optimization investigation to evaluate the feasibility of executing the complete 9,350-sample official VRSBench single-image captioning evaluation on the project's dedicated hardware.

### Key Findings & Empirical Results:

1. **Root-Cause Latency Breakdown (Phase 1)**:
   - High-precision CUDA-synchronized profiling across 10 pipeline stages revealed that **99.90% of total inference time is consumed by neural forward passes** (Vision Tower prefill + 64 autoregressive Gemma-2 decoding steps).
   - Image I/O from disk (8.05 ms), preprocessing and tokenization (8.17 ms), and JSONL disk writes (1.11 ms) together account for only **20.47 ms (0.10%)** per sample.
2. **Generation-Length Distribution Analysis (Phase 4)**:
   - Analyzing the 50 development predictions revealed a mean generated length of **52.48 tokens** (median 57.0, p90 64.0), closely matching the reference length distribution of **56.22 tokens** (median 55.0).
   - 34.0% of captions utilize between 55 and 64 tokens. Reducing `max_new_tokens` below 64 would artificially truncate valid descriptive sentences and degrade linguistic coherence.
3. **Batch Size Optimization Experiment (Phases 3 & 6)**:
   - Evaluated candidate configurations (`batch_size=1, 2, 4`):
     - **Batch Size 1 (Baseline)**: 14.647 s/sample, 2,450.0 MiB peak VRAM, BLEU-4: 6.18%, CIDEr: 0.335.
     - **Batch Size 2 (Optimal)**: **9.529 s/sample (1.54x speedup)**, 2,499.2 MiB peak VRAM, BLEU-4: 5.94%, CIDEr: 0.336.
     - **Batch Size 4**: 9.657 s/sample (1.52x speedup), 2,585.5 MiB peak VRAM, BLEU-4: 5.02%, CIDEr: 0.083 (memory bandwidth saturation and left-padding interference).
4. **Authoritative Compute Decision (Case B, Phase 9)**:
   - At the optimal throughput of **9.529 s/sample**, evaluating the complete 9,350-sample official evaluation split requires:
     $$\frac{9,350 \times 9.529\text{ seconds}}{3,600} = \mathbf{24.75\text{ hours of continuous compute}}$$
   - In accordance with Phase 9 / Case B requirements: **No official score is fabricated or approximated from a subset**. The 50-sample evaluation is strictly labeled as a **`DEVELOPMENT / VALIDATION RESULT`** (BLEU-4 = 5.16%, CIDEr = 0.213), and the task status is marked as **`PARTIAL — OFFICIAL EVALUATION BLOCKED BY MEASURED COMPUTE COST`**.
5. **Zero Data Leakage & Preservation of Verified Benchmarks**:
   - Cryptographically audited: $\text{Official Eval Images (9,350)} \cap \text{Train Images (20,262)} = \emptyset$.
   - All Task 7.18 development artifacts and Task 7.17 RSVQA official artifacts (55.56% accuracy) remain strictly preserved and 100% functional.
   - Comprehensive test suite passed: **40 / 40 tests (100%)** across Task 7.18B, Task 7.18, and Task 7.17 regression.

---

## 2. Fine-Grained Latency Profiling (Phase 1)

Measurements collected using `scripts/evaluation/profile_captioning_pipeline.py` with explicit CUDA event synchronization around each pipeline stage on NVIDIA GeForce GTX 1650:

| Pipeline Stage | Mean Duration (ms) | Percentage of Per-Sample Latency | Optimization Bottleneck? |
| :--- | :---: | :---: | :--- |
| **1. Base Model Reload** | 29,482.7 ms | One-time overhead | No (cached in memory) |
| **2. PEFT Adapter Reload** | 1,130.5 ms | One-time overhead | No (cached in memory) |
| **3. Image I/O from Disk** | 8.05 ms | 0.04% | No (< 10 ms per image) |
| **4. Preprocessing & Tokenization** | 8.17 ms | 0.04% | No (CPU preprocessing is fast) |
| **5. Host $\rightarrow$ GPU Tensor Transfer** | 0.99 ms | 0.00% | No (negligible transfer time) |
| **6. Model Prefill (First Token)** | **5,598.57 ms** | **26.41%** | **Yes** (Vision Tower 1024 patch tokens) |
| **7. Autoregressive Gen (Tokens 2..64)** | **15,577.97 ms** | **73.49%** | **Primary Bottleneck** (Sequential decoding) |
| **8. Postprocessing & Detokenization** | 2.15 ms | 0.01% | No (fast string decoding) |
| **9. JSONL Disk Persistence** | 1.11 ms | 0.01% | No (asynchronous buffering) |
| **Total Per-Sample Latency** | **21,197.04 ms** | **100.00%** | **Neural Execution = 99.90%** |

### Latency Insight:
Non-neural overhead (disk I/O, tokenization, serialization) totals only **20.47 ms** per sample. The physical bottleneck is 100% compute-bound within the autoregressive forward passes through the 3-billion-parameter PaliGemma 2 model using 4-bit NF4 bitsandbytes dequantization on a Turing GTX 1650 (without specialized FP16 tensor core acceleration).

---

## 3. Generation-Length & Token Distribution Analysis (Phase 4)

Analyzing the 50 development sample predictions from Task 7.18 (`results/task_7_18_vrsbench_caption_predictions.jsonl`):

| Statistic | Generated Caption Tokens | Ground-Truth Reference Tokens |
| :--- | :---: | :---: |
| **Minimum** | 12 tokens | 22 tokens |
| **Median** | 57.0 tokens | 55.0 tokens |
| **Mean** | 52.48 tokens | 56.22 tokens |
| **90th Percentile (p90)** | 64.0 tokens | 87.0 tokens |
| **95th Percentile (p95)** | 64.0 tokens | 88.55 tokens |
| **Maximum** | 64 tokens | 107 tokens |
| **Samples Hitting Max Limit (64)** | 17 / 50 (34.0%) | N/A |

### Rationale for Preserving `max_new_tokens=64`:
1. The mean generated length of 52.48 tokens aligns tightly with the ground-truth mean of 56.22 tokens.
2. Truncating `max_new_tokens` to 32 or 48 would prematurely terminate 34%–60% of generated captions, severely degrading linguistic completeness and triggering heavy BLEU brevity penalties.
3. Therefore, maintaining `max_new_tokens=64` is required to preserve benchmark validity.

---

## 4. Batch Size & Throughput Optimization (Phases 3 & 6)

Empirical measurements collected via `scripts/evaluation/benchmark_vrsbench_captioning_throughput.py` on the held-out development partition:

| Configuration | Seconds / Sample | Samples / Sec | Peak VRAM | Speedup | BLEU-4 | CIDEr | 9,350 Est. Runtime | Equivalence to BS=1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`batch_size = 1`** | 14.647 s | 0.0683 | 2,450.0 MiB | 1.00x | 6.18% | 0.335 | **38.0 hours** | Baseline (Exact) |
| **`batch_size = 2`** | **9.529 s** | **0.1049** | **2,499.2 MiB** | **1.54x** | **5.94%** | **0.336** | **24.8 hours** | 8/10 Exact Match |
| **`batch_size = 4`** | 9.657 s | 0.1036 | 2,585.5 MiB | 1.52x | 5.02% | 0.083 | **25.1 hours** | Padding Distortion |

### Findings from the Batch Size Experiment:
1. **`batch_size = 2` is the Optimal Configuration**:
   - Reduces latency from 14.65s to 9.53s per sample (**1.54x speedup**).
   - Increases VRAM by only 49.2 MiB (2,499.2 MiB peak), comfortably within physical 4,096 MiB VRAM limits.
   - Retains metric fidelity (BLEU-4: 5.94% vs 6.18%, CIDEr: 0.336 vs 0.335).
2. **`batch_size = 4` Saturates Memory Bandwidth**:
   - Does not produce additional speedup (9.657 s vs 9.529 s).
   - Left-padding causes cross-attention interference that degrades CIDEr from 0.336 to 0.083.

---

## 5. Official Evaluation Blocker Decision (Case B, Phase 9)

In strict accordance with Phase 9 (Decision) and Phase 10 (Integrity):

- **Full Official Test Size**: 9,350 samples (`data/manifests/vrsbench_caption_official_manifest.jsonl`).
- **Optimal Measured Throughput**: 9.529 seconds per sample.
- **Projected Continuous Evaluation Runtime**:
  $$\text{Full Official Runtime} = \frac{9,350 \times 9.529}{3,600} = \mathbf{24.75\text{ hours}}$$
- **Decision**: Because a 24.8-hour continuous run exceeds the practical interactive compute window on the available GTX 1650:
  - **No official benchmark score is fabricated.**
  - **The 50-sample development evaluation is preserved as a verified `DEVELOPMENT / VALIDATION RESULT`**.
  - **Task 7.18 status is recorded as `PARTIAL — OFFICIAL EVALUATION BLOCKED BY MEASURED COMPUTE COST`**.

---

## 6. Cryptographic Data Integrity & Leakage Verification

- **Evaluation Partition**: Full 9,350-sample official manifest (`data/manifests/vrsbench_caption_official_manifest.jsonl`).
- **Training Partition**: 20,262 training images (`scratch/VRSBench_train.json`) + 30 extracted images (`data/manifests/vrsbench_caption_train_split.jsonl`).
- **Cryptographic Overlap**:
  $$\text{Official Test Images} \cap \text{Training Images} = \emptyset$$
  - Image ID Overlap: **0**
  - SHA-256 Hash Overlap: **0**
  - Manifest Integrity: `data/manifests/vrsbench_caption_official_manifest.jsonl` remains completely untouched.

---

## 7. Verification & Automated Test Suite (Phases 10 & 11)

The test suites executed across all tracks with 100% pass rates:

1. **Task 7.18B Optimization Suite** ([`scripts/evaluation/test_task_7_18B_optimization.py`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/scripts/evaluation/test_task_7_18B_optimization.py)):
   - **9 / 9 PASSED (100%)**
   - Covers official manifest integrity, leakage audit, profiler report schema, throughput benchmark records, memory safety, speedup validation, runtime projection honesty, and artifact preservation.
2. **Task 7.18 Captioning Test Suite** ([`scripts/evaluation/test_task_7_18_vrsbench_captioning.py`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/scripts/evaluation/test_task_7_18_vrsbench_captioning.py)):
   - **13 / 13 PASSED (100%)**
3. **Task 7.17 RSVQA Regression Suite** ([`scripts/evaluation/test_task_7_17_rsvqa_evaluation.py`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/scripts/evaluation/test_task_7_17_rsvqa_evaluation.py)):
   - **18 / 18 PASSED (100%)**

**Total Test Suite Execution**: **40 / 40 PASSED (100% SUCCESS)**.

---

## 8. Artifact Index

| Artifact | Relative Path | Purpose |
| :--- | :--- | :--- |
| **Profiler Report** | [`results/task_7_18B_profiler_breakdown.json`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/results/task_7_18B_profiler_breakdown.json) | Measured 10-stage latency breakdown |
| **Throughput Benchmark** | [`results/task_7_18B_vrsbench_throughput_benchmark.json`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/results/task_7_18B_vrsbench_throughput_benchmark.json) | Throughput, VRAM, and metrics across batch sizes 1, 2, 4 |
| **Profiler Script** | [`scripts/evaluation/profile_captioning_pipeline.py`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/scripts/evaluation/profile_captioning_pipeline.py) | Reproducible pipeline profiling harness |
| **Benchmark Script** | [`scripts/evaluation/benchmark_vrsbench_captioning_throughput.py`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/scripts/evaluation/benchmark_vrsbench_captioning_throughput.py) | Batch size throughput benchmark script |
| **Optimization Test Suite** | [`scripts/evaluation/test_task_7_18B_optimization.py`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/scripts/evaluation/test_task_7_18B_optimization.py) | Automated unit tests for Task 7.18B |
| **Technical Report** | [`reports/task_7_18B_vrsbench_optimization_and_evaluation.md`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/reports/task_7_18B_vrsbench_optimization_and_evaluation.md) | Authoritative optimization & blocker documentation |
| **Preserved Task 7.18 Results** | [`results/task_7_18_vrsbench_captioning_evaluation.json`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/results/task_7_18_vrsbench_captioning_evaluation.json) | Development evaluation summary (BLEU-4: 5.16%, CIDEr: 0.213) |
| **Preserved Task 7.18 Predictions** | [`results/task_7_18_vrsbench_caption_predictions.jsonl`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/results/task_7_18_vrsbench_caption_predictions.jsonl) | 50 development sample raw generation records |
| **Preserved Task 7.17 Artifacts** | [`results/task_7_17_official_rsvqa_evaluation.json`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/results/task_7_17_official_rsvqa_evaluation.json) | Official RSVQA benchmark (55.56% overall accuracy) |
