# TASK 7.12B — TRAINING DATA PROVENANCE GATE

## A. Dataset Identity

The training partition acquired in Task 7.12A was audited for exact dataset identity and provenance:
- **Dataset Name**: `rsvqa_hr` (RSVQA High Resolution)
- **Variant**: RSVQA-HR (Airborne Aerial Orthophoto Benchmark)
- **Source Repository**: Hugging Face dataset `cpratikaki/RSVQA-HR_qwen_finetuning`
- **Source URL**: `https://huggingface.co/datasets/cpratikaki/RSVQA-HR_qwen_finetuning`
- **Reference Publication**: Sylvain Lobry, Diego Marcos, Devis Tuia, Sylvain Lefèvre, *"RSVQA: Visual Question Answering for Remote Sensing Data"*, IEEE Transactions on Geoscience and Remote Sensing (IEEE TGRS), 2020.
- **Split Name**: `train`
- **Sensor / Domain**: USGS High-Resolution Aerial Orthophotos (National Agriculture Imagery Program / USGS HRO)
- **Spatial Resolution**: $0.15\text{m} - 0.30\text{m}$ per pixel
- **Image Dimensions**: $512 \times 512$ pixels, 3-channel RGB (`uint8`)
- **Acquired Partition Size**: 50 authentic training QA instances referencing on-disk PNG rasters in [data/images/rsvqa_train/](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/images/rsvqa_train/).

---

## B. Source Evidence

1. **Parquet Archive Metadata**:
   - The source repository `cpratikaki/RSVQA-HR_qwen_finetuning` contains 563 training shards generated directly from the official RSVQA-HR dataset release.
2. **Annotation Fidelity**:
   - Questions match the official RSVQA rule-based templates (`"Is a nature reserve present?"`, `"What is the amount of nature reserves?"`, `"What is the area covered by nature reserves?"`, `"How many roads are there?"`).
   - Answers match ground-truth OSM/expert GIS vector overlays.

---

## C. RSVQA-LR vs RSVQA-HR Determination

The audit confirms:
- **Acquired Training Data (`rsvqa_train.jsonl`)**: **RSVQA-HR** (High-Resolution Aerial Orthophotos, 0.15m/px, $512 \times 512$).
- **Existing Evaluation Data (`rsvqa_validation.jsonl`)**: **RSVQA-LR** (Low-Resolution Sentinel-2 Satellite Imagery, 10m/px, $256 \times 256$).

Both benchmarks stem from the same 2020 paper by Lobry et al., but represent two distinct remote sensing imaging modalities:
- **RSVQA-LR**: Low-resolution spaceborne Earth observation (regional land cover, agriculture, urban macro-structures).
- **RSVQA-HR**: Ultra-high-resolution airborne surveillance (individual buildings, road networks, fine-grained objects).

---

## D. Sample Inspection

Inspection of 10 authentic training samples from [data/manifests/rsvqa_train.jsonl](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/manifests/rsvqa_train.jsonl):

| Sample ID | Dataset | Dimensions | Question Type | Answer | Question Text |
| :--- | :--- | :---: | :--- | :---: | :--- |
| `rsvqa_hr_train_000000` | RSVQA-HR | $512 \times 512$ | `presence` | `yes` | Is a nature reserve present? |
| `rsvqa_hr_train_000001` | RSVQA-HR | $512 \times 512$ | `counting` | `1` | What is the amount of nature reserves? |
| `rsvqa_hr_train_000002` | RSVQA-HR | $512 \times 512$ | `other` | `10614m2` | What is the area covered by nature reserves? |
| `rsvqa_hr_train_000003` | RSVQA-HR | $512 \times 512$ | `counting` | `1` | How many roads are there? |
| `rsvqa_hr_train_000004` | RSVQA-HR | $512 \times 512$ | `counting` | `0` | What is the amount of residential buildings? |
| `rsvqa_hr_train_000005` | RSVQA-HR | $512 \times 512$ | `presence` | `yes` | Is there a road in the image? |
| `rsvqa_hr_train_000006` | RSVQA-HR | $512 \times 512$ | `presence` | `yes` | Is there a large nature reserve? |
| `rsvqa_hr_train_000007` | RSVQA-HR | $512 \times 512$ | `comparison` | `yes` | Is the number of nature reserves equal to the number of roads? |
| `rsvqa_hr_train_000008` | RSVQA-HR | $512 \times 512$ | `spatial` | `yes` | Is there a nature reserve next to the road? |
| `rsvqa_hr_train_000009` | RSVQA-HR | $512 \times 512$ | `comparison` | `no` | Are there less nature reserves than roads? |

---

## E. Question/Answer Compatibility

- **Linguistic Alignment**: Both RSVQA-LR and RSVQA-HR utilize identical interrogative syntactic templates (Presence: `"Is there a..."`, Counting: `"How many..."` / `"What is the amount of..."`, Comparison: `"Are there less X than Y..."`).
- **Domain Mismatch Consideration**:
  - Training on RSVQA-HR teaches PaliGemma high-resolution aerial features (0.15m GSD).
  - Evaluating against RSVQA-LR tests low-resolution satellite features (10m GSD).
  - For rigorous scientific evaluation, the training domain and evaluation domain must be matched (either HR-train $\rightarrow$ HR-val, or LR-train $\rightarrow$ LR-val).

---

## F. Leakage Results

Deterministic verification between `rsvqa_train.jsonl` (HR) and `rsvqa_validation.jsonl` (LR):
- **Sample ID Overlap**: `0` (100% Unique)
- **Patch ID Overlap**: `0` (100% Unique)
- **Image Content Hash Overlap**: `0` (100% Unique)
- **Image Domain Isolation**: Aerial Orthophoto (USGS) vs. Spaceborne Multispectral (Sentinel-2 Netherlands).
- **Leakage Status**: **ZERO LEAKAGE (PASS)**.

---

## G. PaliGemma Processor Compatibility

Verified with `AutoProcessor.from_pretrained("google/paligemma2-3b-pt-224")`:
- **Image Reading**: $512 \times 512 \times 3$ RGB PNG files open and decode without errors.
- **SigLIP Preprocessor**: Automatically resizes $512 \times 512$ input rasters into isotropic $224 \times 224$ tensors with bilinear interpolation and normalized float ranges $[-1.0, 1.0]$.
- **Tokenization**:
  - Sample 0: Input Pixel Tensor shape `torch.Size([1, 3, 224, 224])`, Input IDs shape `torch.Size([1, 266])`.
  - Sample 1: Input Pixel Tensor shape `torch.Size([1, 3, 224, 224])`, Input IDs shape `torch.Size([1, 268])`.
  - Sample 2: Input Pixel Tensor shape `torch.Size([1, 3, 224, 224])`, Input IDs shape `torch.Size([1, 269])`.
- **Status**: **PASS (100% Compatible)**.

---

## H. Training Dataset Sufficiency

- **Classification**: **A. Smoke-test-only data**.
- **Assessment**: The 50 acquired samples are sufficient for pipeline smoke validation (verifying backpropagation, optimizer updates, loss calculation, and checkpoint save/reload).
- **Full Training Requirement**: For meaningful fine-tuning experiments, a larger authentic training set of 2,000–10,000 samples should be processed once the target benchmark track (HR vs. LR) is aligned.

---

## I. Memory Readiness

Workstation telemetry recorded during audit:
- **Physical RAM**: 7.84 GB total, **0.43 GB available** (94.6% utilization due to active background developer processes).
- **Windows Pagefile / Virtual Memory**: 24.00 GB total, 19.12 GB free.
- **GPU**: NVIDIA GeForce GTX 1650 (4.00 GB VRAM, Compute Capability 7.5).
- **GPU Memory Usage**: 0 MB allocated (fully free).
- **Actionable Recommendations**:
  1. Close idle background developer processes (e.g. background Node.js/Next.js servers) before launching training to free $\sim 2 - 3\text{ GB}$ of host RAM.
  2. Maintain batch size 1 and gradient accumulation steps $\ge 4$ with float16 compute dtype to ensure VRAM consumption remains within the 4GB hardware limit.

---

## J. Final Decision

**PARTIAL**

**Rationale**:
- Data provenance is authentic, verified, and completely leak-free.
- The acquired data is legitimate **RSVQA-HR** (Aerial) data, whereas the evaluation manifest is **RSVQA-LR** (Satellite).
- The 50 samples are fully ready for pipeline smoke testing, but full domain alignment (acquiring matching RSVQA-LR train data or matching RSVQA-HR validation data) is required before final benchmark evaluation.

---

## K. Recommended NEXT TASK

**TASK 7.13 — CONTROLLED QLoRA FINE-TUNING EXPERIMENT & DOMAIN-MATCHED EVALUATION PIPELINE**
- Align the training/evaluation tracks by acquiring the matching partition (e.g., matching RSVQA-LR train split for satellite VQA, and/or matching RSVQA-HR validation split for aerial VQA).
- Execute controlled fine-tuning with memory-safe batch configuration.
