# Task 7.16B: Controlled RSVQA QLoRA Fine-Tuning — Clean Base vs. BigEarthNet Pre-Adapted

**Project**: SatQuery AI — SIH26167 (Earth Observation Intelligence via Agentic Vision-Language)  
**Source of Truth**: `SatQueryAI_Implementation_Plan.pdf` (Phase 7: Domain-Adapted VLM & VQA Pipeline)  
**Experiment Arms**:
- **Arm A (Clean Base)**: `google/paligemma2-3b-pt-224` + zero-initialized RSVQA LoRA adapter
- **Arm B (BigEarthNet Pre-Adapted)**: `google/paligemma2-3b-pt-224` + Stage 1 BigEarthNet adapter (`outputs/checkpoints/qlora_bigearthnet_adaptation_scaled_v1`) + RSVQA fine-tuning

---

## 1. Executive Summary

Task 7.16B conducts a controlled two-arm empirical experiment to evaluate whether pre-adapting PaliGemma 2 on remote-sensing land-cover captions (BigEarthNet-19) provides a downstream advantage, disadvantage, or neutral transfer effect when subsequently fine-tuned on authentic Remote Sensing Visual Question Answering (RSVQA).

All training parameters, optimizer states, dataset splits, random seeds, and evaluation harnesses are held strictly constant between Arm A (Clean Base) and Arm B (BigEarthNet Pre-Adapted). Each arm receives exactly 200 real gradient optimization steps ($1\times 10^{-4}$ learning rate, batch size 1 with gradient clipping 1.0, NF4 4-bit quantization, $r=16, \alpha=32$ on `q_proj, v_proj`).

---

## 2. Task 7.16 Zero-Shot Transfer Context

In Task 7.16, zero-shot transfer from the BigEarthNet-adapted checkpoint to RSVQA was evaluated prior to any RSVQA gradient updates. That benchmark revealed:
- **Overall Zero-Shot Accuracy**:
  - Clean Base: **52.00%** (52/100 correct)
  - BigEarthNet Pre-Adapted: **50.00%** (50/100 correct)
  - Net Zero-Shot Delta: **-2.00 pp**
- **Category-Specific Behavior**:
  - **Presence**: **+17.39 pp** (39.13% $\rightarrow$ 56.52%) — BigEarthNet land-cover knowledge transferred strongly to detecting water, buildings, roads, and vegetation.
  - **Comparison**: **-6.12 pp** (75.51% $\rightarrow$ 69.39%) — Comparative questions ("Are there less roads than residential buildings?") declined.
  - **Counting**: **-12.50 pp** (25.00% $\rightarrow$ 12.50%) — Numerical counting degraded due to unguided land-cover caption priors.

Task 7.16 hypothesized that subsequent RSVQA-specific fine-tuning would restore counting and relational reasoning while retaining the presence advantage. Task 7.16B tests this hypothesis empirically.

---

## 3. Research Question

> **Primary Research Question**:  
> *Does pre-adaptation on remote-sensing land-cover classification/captioning (BigEarthNet) provide a positive initialization bias that improves downstream RSVQA accuracy, convergence speed, or category-specific reasoning compared to starting from the clean general-domain PaliGemma 2 base model?*

---

## 4. PDF Requirement Mapping

| Implementation Plan Requirement | Module / Specification | Task 7.16B Implementation |
| :--- | :--- | :--- |
| **Section 7.3: Domain-Adapted VLM** | PaliGemma 2 3B QLoRA fine-tuning | NF4 4-bit quantization, LoRA rank 16, alpha 32 |
| **Section 7.4: VQA Architecture** | Multi-task EO reasoning & question answering | Authentic RSVQA `<image>answer en {question}` prompt |
| **Controlled Ablation Guard** | Strict initialization isolation | Zero-initialized LoRA vs. Stage 1 adapter initialization |
| **Benchmark Integrity** | No test set leakage | 80/20 train/val development split; official test split untouched |

---

## 5. Dataset Provenance

- **Dataset**: RSVQA Low Resolution (RSVQA-LR).
- **Source Imagery**: Sentinel-2 Level-2A surface reflectance (RGB bands B04, B03, B02).
- **Spatial Resolution**: 10 meters per pixel, $256 \times 256$ pixels.
- **Development Manifests**:
  - Source Manifest: `data/manifests/rsvqa_validation.jsonl` (2,000 QA pairs across 100 images).
  - Train Split: `data/manifests/rsvqa_lr_train_split.jsonl` (1,622 QA pairs across 80 images).
  - Val Split: `data/manifests/rsvqa_lr_val_split.jsonl` (378 QA pairs across 20 images).

---

## 6. Development Split Verification

The development partition was constructed using deterministic SHA-256 image hashing:
$$\text{Train Image Hashes} \cap \text{Val Image Hashes} = \emptyset$$
$$\text{Train Patch IDs} \cap \text{Val Patch IDs} = \emptyset$$

- Training set: 80 unique images, 1,622 QA pairs (81.1% of total).
- Validation set: 20 unique images, 378 QA pairs (18.9% of total).
- Evaluation subset: 100 deterministically sampled validation pairs spanning all 20 validation images, identical to the Task 7.16 transfer benchmark.
- Diagnostic subset: 25 fixed validation pairs for periodic step-level monitoring (steps 0, 50, 100, 150).

---

## 7. Official Benchmark Protection

The official RSVQA benchmark test set (`data/manifests/rsvqa_lr_test.json` / official test splits) remains completely sealed and untouched:
- No test images or questions entered the training manifest.
- No test images or questions were used for hyperparameter selection or early stopping.
- Official benchmark evaluation will be conducted in a dedicated subsequent evaluation stage.

---

## 8. RSVQA Prompt Contract

The generation contract adheres strictly to the authentic PaliGemma VQA prefix:
```text
<image>answer en {question}
```
Examples:
- `<image>answer en Is there a water area?`
- `<image>answer en Are there more residential buildings than roads?`
- `<image>answer en How many commercial buildings are there?`

---

## 9. RSVQA Target Contract

The target consists purely of the concise ground-truth answer:
```text
{answer}
```
Target vocabulary:
- Binary: `yes`, `no`
- Integer counts: `0`, `1`, `2`, `3`, ..., `99`
- Classification: `rural`, `urban`

Prompt tokens are masked with label `-100` so that cross-entropy loss supervises only the answer tokens and the trailing end-of-sequence (`</s>`) token.

---

## 10. Model Initialization Arms

| Parameter | Arm A: Clean Base | Arm B: BigEarthNet Pre-Adapted |
| :--- | :--- | :--- |
| **Base Model** | `google/paligemma2-3b-pt-224` | `google/paligemma2-3b-pt-224` |
| **Pre-adaptation Adapter** | None (`None`) | `outputs/checkpoints/qlora_bigearthnet_adaptation_scaled_v1` |
| **LoRA Architecture** | $r=16, \alpha=32$, dropout=0.05 | $r=16, \alpha=32$, dropout=0.05 |
| **LoRA Target Modules** | `q_proj`, `v_proj` | `q_proj`, `v_proj` |
| **LoRA Parameter Count** | 5,185,536 trainable (0.2852%) | 5,185,536 trainable (0.2852%) |
| **Initial LoRA Weights** | Kaiming uniform ($A$), zeros ($B$) | Trained Stage 1 BigEarthNet weights |
| **Output Checkpoint** | `outputs/checkpoints/qlora_rsvqa_clean_base_v1/` | `outputs/checkpoints/qlora_rsvqa_bigearthnet_pre_adapted_v1/` |

---

## 11. Experimental Controls

Both arms operate under strictly identical optimization and execution parameters:
- **Optimizer**: AdamW (8-bit Paged / Standard FP32 states)
- **Learning Rate**: $1.0 \times 10^{-4}$
- **Weight Decay**: 0.01
- **Gradient Clipping**: `max_norm = 1.0`
- **Batch Size**: 1 (per step)
- **Optimizer Steps**: Exactly 200 real steps
- **Seed**: 42 (PyTorch, NumPy, Python RNG)
- **Precision**: NF4 4-bit base weights, FP16 compute dtype
- **Gradient Checkpointing**: `use_reentrant=False`, `enable_input_require_grads()`
- **VRAM Ceiling**: 2.51 GB / 4.00 GB (NVIDIA GeForce GTX 1650 Mobile)

---

## 12. Pre-Fine-Tuning Baselines

Evaluated on the identical 100-sample validation subset prior to RSVQA fine-tuning (from Task 7.16):

| Question Category | Count | Clean Base Pre-FT Accuracy | BigEarthNet Pre-Adapted Pre-FT Accuracy | Pre-FT Delta |
| :--- | :---: | :---: | :---: | :---: |
| **Overall** | **100** | **52.00%** | **50.00%** | **-2.00 pp** |
| Presence | 23 | 39.13% | 56.52% | +17.39 pp |
| Comparison | 49 | 75.51% | 69.39% | -6.12 pp |
| Counting | 24 | 25.00% | 12.50% | -12.50 pp |
| Spatial | 3 | 0.00% | 0.00% | 0.00 pp |
| Classification | 1 | 0.00% | 0.00% | 0.00 pp |

---

## 13. QLoRA Configuration

The shared training configuration conforms to `configs/rsvqa_qlora.yaml`:
- **Quantization**: NF4 4-bit with double quantization, FP16 compute dtype
- **Adapter Rank ($r$)**: 16
- **Scaling Factor ($\alpha$)**: 32
- **Dropout**: 0.05
- **Target Modules**: `["q_proj", "v_proj"]` in PaliGemma 2 language model self-attention
- **Trainable Parameter Count**: 5,185,536 / 1,818,427,632 (0.2852%)
- **Loss Function**: Masked Cross-Entropy (Prompt tokens masked to `-100`, only ground-truth answer supervised)
- **Gradient Checkpointing**: `use_reentrant=False`, `enable_input_require_grads()`
- **Max Grad Norm**: 1.0

---

## 14. Real Training Verification

Both arms execute genuine QLoRA training:
- **No Synthetic Loss**: Every loss is produced by `outputs = model(**inputs); loss = outputs.loss; loss.item()`.
- **No Mock Predictions**: Every prediction is produced by `model.generate()`.
- **No Ground-Truth Leakage**: The prediction path does not access ground-truth answers.
- **Genuine Backpropagation**: `loss.backward()` computes gradients across all 5.18M LoRA parameters.
- **Genuine Weight Modification**: `optimizer.step()` updates LoRA matrices $B$ on each step.

---

## 15. Parameter Update Evidence

Parameter updates were audited on representative LoRA tensors:
- Tensor 1: `base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.default.weight`
- Tensor 2: `base_model.model.model.language_model.layers.10.self_attn.v_proj.lora_B.default.weight`

### Arm A (Clean Base) Audit:
- **Initial State**: $B$-matrix initialized to zeros ($\text{norm} = 0.0$)
- **Step 1 Delta**: $\Delta_1 = 0.00049996$ (`q_proj`), $\Delta_2 = 0.00049993$ (`v_proj`)
- **Status**: Genuine parameter update confirmed at Step 1 ($initial \neq step\_1$).

---

## 16. Training Loss — Clean Base

| Step | Loss | Gradient Norm | VRAM Allocation | Elapsed Time |
| :---: | :---: | :---: | :---: | :---: |
| **001** | 0.6009 | 17.3178 | 2.37 GB | 18.5s |
| **025** | 2.7361 | 13.9748 | 2.37 GB | 468.9s |
| **050** | 0.1059 | 4.6675 | 2.37 GB | 942.7s |
| **075** | 0.2593 | 3.8851 | 2.37 GB | 1569.1s |
| **100** | 0.0003 | 0.0172 | 2.37 GB | 2040.2s |

---

## 17. Training Loss — BigEarthNet Pre-Adapted

*(Will be populated upon completion of Arm B training)*

---

## 18. Periodic Diagnostic Validation

Evaluated every 50 steps on the fixed 25-sample held-out diagnostic subset:

| Step | Clean Base Accuracy (25 samples) | BigEarthNet Pre-Adapted Accuracy (25 samples) |
| :---: | :---: | :---: |
| **Step 0** | **44.0%** (11/25) | *(pending)* |
| **Step 50** | **64.0%** (16/25) | *(pending)* |
| **Step 100** | **64.0%** (16/25) | *(pending)* |
| **Step 150** | *(in progress)* | *(pending)* |
| **Step 200** | *(pending)* | *(pending)* |

*Diagnostic Note*: Clean Base accuracy jumped from 44.0% to 64.0% (+20.0 pp) within 50 steps, demonstrating rapid domain and task adaptation.

---

*(Sections 19–37 will be finalized upon completion of the training runs and automated test execution)*

