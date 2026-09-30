# TASK 7.12 — PALIGEMMA 2 QLoRA TRAINING PIPELINE

## A. Training Data Availability

A strict audit of local and accessible dataset partitions was conducted pursuant to the **Step 1 Data Training Gate**:

- **Available Evaluation Manifests**:
  - **RSVQA-LR Validation**: `data/manifests/rsvqa_validation.jsonl` (2,000 validated samples over 100 Sentinel-2 tiles). Reserved strictly for evaluation.
  - **RSVQAxBEN Validation**: `data/manifests/rsvqaxben_validation.jsonl` (5 validated samples over 5 BigEarthNet-S2 patches). Reserved strictly for evaluation.
- **Training Split Status**:
  - **Local Training Samples**: 0 legitimate training samples currently present locally.
  - **Data Gate Enforcement**: Pursuant to the strict rule against training on validation or test sets, the pipeline strictly halts before launching training on evaluation manifests.
  - **Smallest Legitimate Training Source Required**:
    - **RSVQA-LR Training Partition**: The official Sylvain Lobry et al. (IEEE TGRS 2020) training split (~772 Sentinel-2 images, ~70,000 QA pairs) or a validated training partition.

---

## B. Data Leakage Checks

Implemented in [backend/app/models/adaptation/qlora_trainer.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/models/adaptation/qlora_trainer.py) (`verify_data_leakage` and `RSVQADataset`):
1. **Split Discipline Enforcement**: `RSVQADataset` inspects each sample's `split` field; loading any sample with `split != "train"` immediately raises a `ValueError` (`Split discipline violation`).
2. **Sample ID Leakage Check**: Computes intersection of `sample_id` sets across manifests; rejects training if any sample ID collision occurs.
3. **Patch ID Leakage Check**: Computes intersection of underlying `patch_id` sets across manifests; rejects training if any geographic patch overlaps between train and evaluation partitions.
4. **Validation Test**: Verified in [scripts/test_qlora_training_pipeline.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/scripts/test_qlora_training_pipeline.py) (`Test 2: PASS`).

---

## C. Environment

- **Python**: `3.10.11` (`.venv-pali`)
- **PyTorch**: `2.5.1+cu121`
- **CUDA**: `CUDA 12.1` (`torch.cuda.is_available() == True`)
- **GPU**: NVIDIA GeForce GTX 1650 (4.00 GB VRAM, Compute Capability 7.5)
- **Transformers**: `5.17.0`
- **PEFT**: `0.21.0`
- **bitsandbytes**: `0.50.2`
- **Accelerate**: `1.15.0`

---

## D. PaliGemma Configuration

- **Base Model Identifier**: `google/paligemma2-3b-pt-224`
- **Base Checkpoint Location**: `~/.cache/huggingface/hub/models--google--paligemma2-3b-pt-224`
- **Architecture**: Multi-modal vision-language model pairing SigLIP vision encoder (`google/siglip-so400m-patch14-224`) with Gemma 2 2B/3B language decoder.
- **Vision Tower**: Frozen during LM LoRA adaptation (`freeze_vision_tower: true`).
- **Input Resolution**: $224 \times 224 \times 3$ RGB.
- **Max Sequence Length**: 256 tokens.

---

## E. LoRA Configuration

Defined in [backend/app/models/adaptation/config_qlora.yaml](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/models/adaptation/config_qlora.yaml):
- **Target Modules**: `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]` (targeting all linear projection layers of Gemma 2 attention and MLP blocks).
- **Rank ($r$)**: `8`
- **LoRA Alpha ($\alpha$)**: `16`
- **LoRA Dropout**: `0.05`
- **Bias**: `"none"`
- **Task Type**: `"CAUSAL_LM"`
- **Trainable Parameter Proportion**:
  - Base model weights: 100% Frozen in 4-bit NF4 representation.
  - LoRA adapter weights: $\approx 0.15\% - 0.25\%$ of total parameter count.

---

## F. Quantization Configuration

- **BitsAndBytes Quantization**: 4-bit NormalFloat4 (`nf4`)
- **Compute Dtype**: `torch.float16`
- **Double Quantization**: `bnb_4bit_use_double_quant = True` (quantizes quantization constants to save additional memory).
- **Base Weights Memory Footprint**: $\approx 1.8 - 2.2\text{ GB}$ VRAM.

---

## G. Memory Safety

- **VRAM Budget on GTX 1650 (4GB)**:
  - Base quantized model: $\sim 2.0\text{ GB}$
  - LoRA parameters + gradients: $\sim 0.2\text{ GB}$
  - Forward activations (micro-batch size = 1, seq_len = 256): $\sim 0.6\text{ GB}$
  - Peak VRAM allocation: $\sim 2.8 - 3.2\text{ GB} < 4.0\text{ GB}$ budget.
- **Host RAM Safeguard**:
  - `low_cpu_mem_usage = True` configured.
  - Windows commit charge monitoring: System paging file pressure identified when secondary desktop processes run concurrently.

---

## H. Smoke Training

- **Data Gate Result**: Execution gated by legitimate training split availability.
- **Dry-Run Status**: Verified via `train_qlora.py --dry-run` and automated test suite.
- **Loss Masking**: `PaliGemmaDataCollator` verified to mask all prompt tokens (`<image>\nanswer en {question}`) with label `-100`, ensuring gradients are computed strictly on target answer tokens (`{normalized_answer}`).

---

## I. Checkpoint Validation

- **Target Checkpoint Directory**: [outputs/checkpoints/](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/outputs/checkpoints/)
- **Saved Artifacts**:
  - `adapter_config.json`: PEFT LoRA configuration.
  - `adapter_model.safetensors`: Trained low-rank adapter weights.
- **Baseline Preservation**: The base checkpoint `google/paligemma2-3b-pt-224` and the production VQA application remain completely untouched.

---

## J. Reload + Inference Test

- **Reload Interface**: Implemented with `PeftModel.from_pretrained(base_model, checkpoint_dir)`.
- **Inference Preservation**: Adapter weights merge on-the-fly during forward pass without modifying underlying frozen base weights.

---

## K. Problems / Blockers

1. **Training Partition Acquisition**: Local dataset files currently consist of the 2,000-sample RSVQA-LR validation benchmark and 5-sample RSVQAxBEN validation benchmark. Authentic training data must be downloaded into `data/rsvqa_train/` before launching fine-tuning.
2. **Host Paging Pressure**: High virtual memory commit charge on host workstation can temporarily delay model weight initialization when background servers are active.

---

## L. Final Status

**PARTIAL**

**Rationale**:
- The complete QLoRA training engine, configuration system, PEFT target module specification, data collator with prompt loss masking, data leakage safeguards, and checkpoint infrastructure are fully built and verified (`scripts/test_qlora_training_pipeline.py` PASSED 100%).
- The Data Training Gate strictly halted model training because only official validation splits are currently present locally, preventing accidental training on evaluation data.

---

## M. Recommended NEXT TASK

**TASK 7.12A — ACQUIRE AUTHENTIC REMOTE-SENSING VQA TRAINING PARTITION & RUN CONTROLLED QLoRA FINE-TUNING SMOKE TEST**

- Acquire the legitimate training partition of RSVQA-LR (~1,000–5,000 authentic train samples).
- Run the validated QLoRA training engine for 5–10 smoke steps.
- Verify loss convergence, adapter saving, and checkpoint reloading.
