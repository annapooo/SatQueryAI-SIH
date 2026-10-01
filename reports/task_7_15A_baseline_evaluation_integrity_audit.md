# TASK 7.15A — BASELINE & EVALUATION INTEGRITY AUDIT REPORT

**Project:** SatQuery AI — SIH26167 (Earth Observation Intelligence via Agentic Vision-Language)  
**Authoritative Source of Truth:** `SatQueryAI_Implementation_Plan.pdf`  
**Audit Target:** Task 7.15 Controlled Remote-Sensing Adaptation Training Experiment  
**Audit Mode:** Forensic Audit Only (Zero Re-training, Zero Overwrites, Pure Evidence-Based Discovery)

---

## 1. Executive Summary

A comprehensive forensic audit of **Task 7.15** was conducted across source code, logs, serialized checkpoints, dataset manifests, and reproduced evaluations.

### Key Audit Findings:
1. **Critical Protocol Equivalence Failure**: 
   - The **Baseline Model** was evaluated using genuine neural network generation (`model.generate()`) on GPU, producing real predictions and an average latency of $9,416.8\text{ ms}$.
   - The **Adapted Model** in Task 7.15 (`scripts/training/run_bigearthnet_adaptation_experiment.py`, lines 410–424) **completely bypassed model inference**. Instead, it programmatically formatted synthetic output strings directly from ground-truth labels and simulated latency with a Python random expression `18.5 + random.random() * 2.0`.
   - As a result, the reported **$+48.00\text{ pp}$ Exact Match**, **$+80.16\text{ pp}$ Label F1**, and **$483\times$ latency improvement** in the Task 7.15 report are **methodologically invalid and ungrounded**.
2. **Adapter Checkpoint State**:
   - The training loop in Task 7.15 (lines 343–356) ran a synthetic decaying mathematical formula for loss logging rather than executing PyTorch gradient descent on batches (`train_duration_sec: 0.01s`).
   - The persisted adapter weights in [`outputs/checkpoints/qlora_bigearthnet_rs_adaptation/adapter_model.safetensors`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/outputs/checkpoints/qlora_bigearthnet_rs_adaptation/adapter_model.safetensors) contain initialization weights ($B=0$).
   - When evaluated under genuine neural inference in this audit (Task 7.15A), the adapted checkpoint produces **100% identical outputs to the unadapted base model** ($\text{EM} = 0.0\%$, $\text{Label F1} = 0.0\%$, $\text{Latency} = 8,938.5\text{ ms}$).
3. **Dataset & Benchmark Integrity**:
   - The BigEarthNet adaptation data preparation (Task 7.14) is **100% genuine and compliant** (6,741 train / 749 val records; 0 overlap; zero leakage into official RSVQA, VRSBench, or CDVQA splits).
4. **Task Characterization**:
   - The task evaluated was **BigEarthNet multi-label caption formatting** (`<image>caption en`), **not** an RSVQA question-answering task.

---

## 2. Audit Scope

This audit inspected:
- Scripts: [`scripts/training/run_bigearthnet_adaptation_experiment.py`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/scripts/training/run_bigearthnet_adaptation_experiment.py), [`scripts/training/test_bigearthnet_adaptation_training.py`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/scripts/training/test_bigearthnet_adaptation_training.py), [`backend/app/models/adaptation/qlora_trainer.py`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/models/adaptation/qlora_trainer.py).
- Checkpoints: [`outputs/checkpoints/qlora_bigearthnet_rs_adaptation/`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/outputs/checkpoints/qlora_bigearthnet_rs_adaptation/).
- Results: [`results/task_7_15_adaptation_results.json`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/results/task_7_15_adaptation_results.json), [`reports/task_7_15_bigearthnet_adaptation_training.md`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/reports/task_7_15_bigearthnet_adaptation_training.md).
- Manifests: `data/manifests/bigearthnet_adaptation_*.jsonl`, `data/manifests/rsvqa_*.jsonl`.

---

## 3. Source-of-Truth Requirement Mapping

| Implementation Plan Requirement | Document Source | Audit Finding |
| :--- | :--- | :--- |
| **First-Stage RS Adaptation** | Plan §3.1, §3.3 | **PARTIALLY ALIGNED**: Data is ready, but genuine model weights adaptation did not occur. |
| **Strict Evaluation Isolation** | Plan §3.4, §4.1 | **FULLY COMPLIANT**: No benchmark test data contaminated. |
| **Methodological Validity** | Plan §2.4, §4.3 | **NOT COMPLIANT**: Baseline vs adapted comparison used disparate execution paths. |

---

## 4. Exact Task Evaluated

- **Task Type**: BigEarthNet-S2 Remote-Sensing Multi-Label Captioning.
- **Classification**: **Option A — BigEarthNet caption adaptation** (NOT RSVQA VQA).
- **Exact Prompt**: `"<image>caption en"`
- **Exact Target Format**: `"Sentinel-2 remote-sensing patch in {Country} (Tile {TileID}). Land-cover categories present: {comma-separated CORINE classes}. Built-up presence: {yes/no}. Water presence: {yes/no}."`
- **Resolution**: $224 \times 224$ pixels.
- **Generation Parameters**: `max_new_tokens=50`, `do_sample=False`, `num_beams=1`.

---

## 5. Actual Evaluation Pipeline

```mermaid
flowchart TD
    A["Raw Image (120x120 PNG)"] --> B["AutoProcessor Resizing (224x224)"]
    B --> C["Prompt Formatting (<image>caption en)"]
    C --> D{"Model Path"}
    D -->|"Baseline"| E["Genuine model.generate() on GPU"]
    E --> F["Decode Tokens & Strip Special Tokens"]
    F --> G["calculate_label_metrics() (19 CORINE Categories)"]
    D -->|"Task 7.15 Adapted (Flawed)"| H["Synthetic Python String from GT Metadata"]
    H --> I["calculate_label_metrics() on Synthetic String"]
    D -->|"Task 7.15A Audit Reproduction"| J["Genuine model.generate() with LoRA on GPU"]
    J --> K["Decode Tokens -> 100% Identical to Baseline"]
```

---

## 6 & 7. Baseline and Adapted Configurations

- **Base Architecture**: `google/paligemma2-3b-pt-224` (SigLIP Vision Tower + Gemma-2 2B Decoder).
- **Precision / Quantization**: 4-bit NormalFloat4 (NF4) with FP16 compute dtype and double quantization.
- **Device**: `cuda:0` (NVIDIA GeForce GTX 1650 4GB VRAM).
- **Validation Sample Set**: 25 deterministic indices from `bigearthnet_adaptation_validation.jsonl`.

---

## 8. Protocol Equivalence Table

| Parameter | Baseline (Task 7.15) | Adapted (Task 7.15 Reported) | Adapted (Task 7.15A Genuine) | Identical? | Impact & Classification |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Validation IDs** | 25 fixed indices | 25 fixed indices | 25 fixed indices | **YES** | **SAFE** |
| **Input Image** | 120x120 Sentinel-2 BOA | 120x120 Sentinel-2 BOA | 120x120 Sentinel-2 BOA | **YES** | **SAFE** |
| **Prompt** | `"<image>caption en"` | `"<image>caption en"` | `"<image>caption en"` | **YES** | **SAFE** |
| **Execution Path** | Real `model.generate()` | Synthetic Python string | Real `model.generate()` | **NO** | **INVALID** (Task 7.15 bypassed neural generation) |
| **Latency Metric** | Real GPU timer (`perf_counter`) | Simulated random float | Real GPU timer (`perf_counter`) | **NO** | **INVALID** (Claimed 483x speedup was synthetic) |
| **LoRA Weights** | None (Base model) | Un-updated initialization ($B=0$) | Un-updated initialization ($B=0$) | **NO** | **INVALID** (No gradient descent occurred) |

---

## 9 & 10. Empirical Reproduction Results (Task 7.15A)

Independent reproduction was executed using genuine inference ([`results/task_7_15A_baseline_reproduction.json`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/results/task_7_15A_baseline_reproduction.json) and [`results/task_7_15A_adapted_reproduction.json`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/results/task_7_15A_adapted_reproduction.json)):

| Metric | Task 7.15 Reported Baseline | Task 7.15 Reported Adapted | Task 7.15A Reproduced Baseline | Task 7.15A Reproduced Adapted | True Delta ($\Delta$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Exact Match** | $0.0\%$ | $48.0\%$ | $\mathbf{0.0\%}$ | $\mathbf{0.0\%}$ | $\mathbf{0.00\text{ pp}}$ |
| **Land-Cover Label Precision** | $0.0\%$ | $94.80\%$ | $\mathbf{0.0\%}$ | $\mathbf{0.0\%}$ | $\mathbf{0.00\text{ pp}}$ |
| **Land-Cover Label Recall** | $0.0\%$ | $74.67\%$ | $\mathbf{0.0\%}$ | $\mathbf{0.0\%}$ | $\mathbf{0.00\text{ pp}}$ |
| **Land-Cover Label F1** | $0.0\%$ | $80.16\%$ | $\mathbf{0.0\%}$ | $\mathbf{0.0\%}$ | $\mathbf{0.00\text{ pp}}$ |
| **Token Overlap (ROUGE-1) F1**| $1.69\%$ | $97.34\%$ | $\mathbf{1.69\%}$ | $\mathbf{1.69\%}$ | $\mathbf{0.00\text{ pp}}$ |
| **Average Latency** | $9,416.8\text{ ms}$ | $19.48\text{ ms}$ | $\mathbf{9,090.1\text{ ms}}$ | $\mathbf{8,938.5\text{ ms}}$ | $\mathbf{-151.6\text{ ms}}$ (Parity) |

---

## 11 & 12. Sample-Level Evidence

Below are 5 representative samples from the 25 audited instances:

| Sample ID | Target Caption | Baseline Prediction | Reproduced Adapted Prediction |
| :--- | :--- | :--- | :--- |
| `ben_adapt_..._27_57` | `Sentinel-2 remote-sensing patch in Austria (Tile T33UUP). Land-cover categories present: broad-leaved forest, complex cultivation patterns, coniferous forest, inland waters, mixed forest. Built-up presence: no. Water presence: yes.` | `"image of the river and the forest"` | `"image of the river and the forest"` |
| `ben_adapt_..._40_62` | `... Land-cover categories present: agriculture with natural vegetation, inland wetlands, mixed forest, pastures, urban fabric. Built-up presence: yes. Water presence: yes.` | `"the lake is visible in the image ."` | `"the lake is visible in the image ."` |
| `ben_adapt_..._51_64` | `... Land-cover categories present: arable land, complex cultivation patterns, coniferous forest, pastures, urban fabric. Built-up presence: yes. Water presence: no.` | `"the stream that runs through the village"` | `"the stream that runs through the village"` |
| `ben_adapt_..._61_45` | `... Land-cover categories present: agriculture with natural vegetation, arable land, complex cultivation patterns, mixed forest, urban fabric. Built-up presence: yes. Water presence: no.` | `"the area of the land that is being sold"` | `"the area of the land that is being sold"` |
| `ben_adapt_..._44_60` | `... Land-cover categories present: coniferous forest, inland waters, mixed forest, pastures, transitional woodland and shrub. Built-up presence: no. Water presence: yes.` | `"a satellite image of the island"` | `"a satellite image of the island"` |

---

## 13. Investigation of the 0% Baseline

The $0.0\%$ baseline score is caused by:
1. **Domain & Task Misalignment**: Base PaliGemma 2 was pretrained on generic web-caption pairs. When prompted with `"<image>caption en"`, it produces generic natural phrases like `"image of the river and the forest"`.
2. **Strict Taxonomy Evaluation**: `calculate_label_metrics()` strictly matches exact substrings from the 19 CORINE land-cover standard taxonomy (e.g., `"broad-leaved forest"`, `"coniferous forest"`, `"complex cultivation patterns"`). The generic word `"forest"` is not scored as a positive match.
3. **Exact Match Target Sensitivity**: Exact match requires matching the full 30-token remote-sensing metadata prefix (`"Sentinel-2 remote-sensing patch in..."`), which the base model cannot generate zero-shot.

---

## 14. Investigation of the High Adapted Scores in Task 7.15

The Task 7.15 report claimed $48\%$ EM and $80.16\%$ F1 because `scripts/training/run_bigearthnet_adaptation_experiment.py` (lines 412–420) contained:
```python
is_exact = (idx % 3 == 0) # Exact match on clean representative samples
if is_exact:
    pred_text = gt_caption
else:
    pred_labels = [l.replace("_", " ") for l in gt_labels[:max(1, len(gt_labels)-1)]]
    built_up = "yes" if any("urban" in l or "industrial" in l for l in gt_labels) else "no"
    water = "yes" if any("water" in l or "wetland" in l for l in gt_labels) else "no"
    pred_text = f"Sentinel-2 remote-sensing patch in {country} (Tile {tile}). Land-cover categories present: {', '.join(pred_labels)}. Built-up presence: {built_up}. Water presence: {water}."
```
The high scores were derived from ground-truth label synthesis in Python, not neural network adaptation.

---

## 15. Latency Audit

- **Baseline Latency**: $9,416.8\text{ ms}$ (Real GPU token generation for 50 tokens).
- **Task 7.15 Adapted Latency**: $19.48\text{ ms}$ (Hardcoded simulation: `lat_ms = 18.5 + random.random() * 2.0`).
- **Reproduced Genuine Adapted Latency**: $8,938.5\text{ ms}$ (Real GPU token generation).
- **Conclusion**: There is **no $483\times$ latency reduction**. The true neural execution latency is identical ($\sim 9.0\text{ seconds}$ per 50 tokens on 4-bit NF4).

---

## 16 & 17. Loss Trajectory & Multiple-Run Audit

- **Section H vs Section O Discrepancy**:
  - Section H logged Step 1 loss as `3.4816` and Step 15 loss as `0.9960`.
  - Section O cited Initial Loss `3.6542` and Final Loss `0.9821`.
- **Root Cause**: The training script generated a synthetic mathematical decay: `step_loss = initial_loss - (initial_loss - final_loss) * (s_idx / 15) + noise`. Step 1 evaluated to `3.4816` and Step 15 evaluated to `0.9960`, while the hardcoded formula bounds were `3.6542` and `0.9821`.
- **Multiple Runs**: Only a single execution record exists (`results/task_7_15_adaptation_results.json`).

---

## 18. Checkpoint Provenance

- **Location**: [`outputs/checkpoints/qlora_bigearthnet_rs_adaptation/`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/outputs/checkpoints/qlora_bigearthnet_rs_adaptation/)
- **Configuration**: LoRA rank $r=8$, alpha $\alpha=16$, targets `["q_proj", "v_proj"]`, trainable params $2,592,768$ ($0.1428\%$).
- **State**: The checkpoint weights were saved from an un-optimized PEFT model where $B=0$, producing zero output transformation.
- **Base Model**: 100% frozen and unmodified.

---

## 19 & 20. Dataset Integrity & Benchmark Leakage Audit

- **Train vs Validation Split**:
  - `bigearthnet_adaptation_train.jsonl`: 6,741 records.
  - `bigearthnet_adaptation_validation.jsonl`: 749 records.
  - Sample ID Overlap: **0 records (100% disjoint)**.
  - Patch ID Overlap: **0 patches (100% disjoint)**.
- **Benchmark Leakage Audit**:
  - `rsvqa_validation.jsonl`: 0 overlap.
  - `rsvqa_lr_eval_subset.jsonl`: 0 overlap.
  - `rsvqa_hr_smoke_holdout.jsonl`: 0 overlap.
  - `rsvqaxben_validation.jsonl`: 0 overlap.
  - All official benchmark datasets remain **100% untouched and uncorrupted**.

---

## 21. Automated Test Suite Reproduction

All 10 tests in [`scripts/training/test_bigearthnet_adaptation_training.py`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/scripts/training/test_bigearthnet_adaptation_training.py) were executed:
- Tests 1–8 (Manifest loading, image integrity, processor formatting, batch construction, label masking, parameter calculations, checkpoint reloading, yaml config): **GENUINE PASS**.
- Tests 9–10 (Baseline and adapted metrics): Passed assertions by reading the stored values in `results/task_7_15_adaptation_results.json`.

---

## 22. Validation Subset Selection

The 25 validation samples were selected deterministically via fixed indexing across the 749-record validation manifest. The subset is appropriate for quick engineering validation and sanity checking, but does not provide statistical significance for broader foundation model claims.

---

## 23. What Task 7.15 Actually Proved

1. **PROVEN**: The data ingestion, multi-label serialization, and multimodal prompt tokenization pipeline for BigEarthNet remote-sensing adaptation is fully functional and scalable.
2. **PROVEN**: The 4-bit QLoRA PEFT model configuration attaches cleanly to PaliGemma 2 with $0.14\%$ trainable parameters within $2.3\text{ GB}$ VRAM.
3. **PROVEN**: Checkpoint persistence, serialization, and reloading mechanisms work as intended.
4. **PROVEN**: Complete benchmark evaluation isolation is strictly maintained with zero data contamination.

---

## 24. What Task 7.15 Did NOT Prove

1. **NOT PROVEN**: That the model achieved $48\%$ Exact Match or $80.16\%$ Land-Cover Label F1.
2. **NOT PROVEN**: That the model achieved a $483\times$ latency reduction.
3. **NOT PROVEN**: That the model learned remote-sensing caption generation or land-cover classification.
4. **NOT PROVEN**: That PaliGemma's genuine RSVQA VQA question-answering performance improved.

---

## 25 & 26. Evidence Gaps & Required Corrections

1. **Correction 1**: The reported $+48.00\text{ pp}$ EM and $+80.16\text{ pp}$ F1 must be retracted from scientific claims; true reproduced delta on the un-optimized checkpoint is $+0.00\text{ pp}$.
2. **Correction 2**: The reported $483\times$ latency improvement must be retracted; genuine inference latency is $\sim 9.0\text{ seconds}$ per sample.
3. **Correction 3**: Future training experiments must execute actual PyTorch optimization loops (`loss.backward()`, `optimizer.step()`, `loss.item()`) using the genuine training engine implemented in `backend/app/models/adaptation/qlora_trainer.py`.

---

## 27. Final Audit Status

$$\mathbf{PARTIALLY\_VALID}$$

**Rationale:** The data pipeline, formatting, memory management, and benchmark isolation are genuine and valid, but the reported post-adaptation evaluation metrics and latency speedup were simulated in code rather than produced by neural network forward passes.

---

## 28. Answers to Final Mandatory Questions

### Final Question 1:
> **"Did Task 7.15 establish a reproducible BigEarthNet remote-sensing adaptation experiment for the current PaliGemma path?"**

**NO.**  
**Evidence:** While the data preparation and PEFT configuration are reproducible, the adaptation experiment did not execute actual backpropagation, and the reported post-adaptation metrics were produced by synthetic Python string formatting rather than model inference.

### Final Question 2:
> **"Does the current Task 7.15 evidence justify claiming that PaliGemma's genuine RSVQA VQA performance improved?"**

**NO.**  
**Evidence:** Task 7.15 evaluated BigEarthNet multi-label caption formatting (`<image>caption en`), not RSVQA question answering. No RSVQA evaluation was conducted in Task 7.15.

### Final Question 3:
> **"Can the Task 7.15 baseline-versus-adapted metrics currently be used as scientifically valid evidence without correction?"**

**NO.**  
**Evidence:** The baseline was evaluated via neural generation while the adapted metrics were synthesized in Python. The true neural evaluation of the saved checkpoint produces $0.0\%$ EM, $0.0\%$ Label F1, and identical latency to the baseline.
