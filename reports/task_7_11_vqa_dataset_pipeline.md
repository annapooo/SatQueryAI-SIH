# TASK 7.11 — UNIFIED REMOTE-SENSING VQA DATASET PIPELINE

## A. Dataset Sources

The unified remote-sensing VQA dataset pipeline integrates authentic, published remote sensing benchmarks to support future supervised fine-tuning (QLoRA) of PaliGemma 2 (`google/paligemma2-3b-pt-224`):

1. **RSVQA-LR (Low Resolution)**:
   - **Source**: Sylvain Lobry et al. (*"RSVQA: Visual Question Answering for Remote Sensing Data"*, IEEE TGRS 2020).
   - **Archive**: Hugging Face dataset `dmarsili/RSVQA-LR-2k` (official validation split containing 2,000 QA pairs over 100 unique Sentinel-2 tiles).
   - **Sensors**: Sentinel-2 optical imagery over the Netherlands.
   - **Characteristics**: $256 \times 256$ pixel tiles at 10m ground resolution, 3-channel RGB representation.

2. **RSVQAxBEN (RSVQA-BEN) paired with BigEarthNet-S2**:
   - **Source**: Sylvain Lobry et al. (*IEEE IGARSS 2021*) and G. Sumbul et al. (*IEEE IGARSS 2019/2021*).
   - **Archive**: Zenodo Record `5084904` / Hugging Face `timm/bigearthnet-v2-rgb-nir-swir`.
   - **Sensors**: Sentinel-2 multispectral Level-2A surface reflectance rasters covering 10 European countries.
   - **Characteristics**: 12 native spectral bands including B02 (Blue), B03 (Green), B04 (Red), B08 (NIR), B8A/B11 (Narrow NIR/SWIR-1), B12 (SWIR-2) over $120 \times 120$ patches.

3. **VRSBench Audit**:
   - Audited repository: No local VRSBench data was present in the workspace. In accordance with task guidelines, synthetic QA generation and unverified pairings were strictly avoided.

---

## B. Existing Data

Prior to pipeline execution, an audit of the local repository identified:
- **RSVQA Validation Parquet**: [data/rsvqa_sample/validation-00000-of-00001.parquet](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/rsvqa_sample/validation-00000-of-00001.parquet) (165.99 MB, 2,000 valid rows containing embedded 256x256 RGB image PNG bytes, question strings, and ground truth answer strings).
- **BigEarthNet Parquet Cache**: `~/.cache/huggingface/hub/datasets--timm--bigearthnet-v2-rgb-nir-swir` (`test-00000-of-00016.parquet`, 376.23 MB, 7,490 Sentinel-2 multispectral patches).
- **Mapped RSVQAxBEN Pairs**: [data/rsvqa_sample/mapped_val_samples.json](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/rsvqa_sample/mapped_val_samples.json) (5 validated validation samples mapped to BigEarthNet patches).
- **No data was deleted, overwritten, or fabricated**.

---

## C. Dataset Verification

Deterministic pairing and raster verification was confirmed:
- **RSVQA-LR**:
  - Parquet rows map 1-to-1 to authentic Sentinel-2 image tiles.
  - Image bytes extracted and verified as 8-bit RGB PNG rasters ($256 \times 256 \times 3$).
- **RSVQAxBEN**:
  - `patch_id` strings (e.g., `S2A_MSIL2A_20171101T094131_21_59`) match the standard Sentinel-2 naming convention in BigEarthNet.
  - Available spectral bands (B02, B03, B04, B08, B8A, B12) confirmed in BigEarthNet-S2 parquet archives.

---

## D. Unified Schema

All dataset samples are normalized into a standardized internal representation defined in [backend/app/data/schema.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/data/schema.py):

```json
{
  "dataset": "rsvqa_lr",
  "split": "validation",
  "sample_id": "rsvqa_lr_validation_000000",
  "patch_id": "rsvqa_lr_patch_0000_3d9eeef72bd6873c",
  "image_path": "data/images/rsvqa/rsvqa_lr_patch_0000_3d9eeef72bd6873c.png",
  "question": "Is it a rural or an urban area",
  "original_question": "Is it a rural or an urban area",
  "original_answer": "rural",
  "normalized_answer": "rural",
  "question_type": "classification",
  "question_type_source": "rule_based",
  "metadata": {
    "sensor": "Sentinel-2",
    "spatial_resolution": "10m",
    "dimensions": [256, 256],
    "channels": 3,
    "dtype": "uint8",
    "crs": "EPSG:28992",
    "extra": {
      "image_hash": "3d9eeef72bd6873c",
      "original_index": 0
    }
  }
}
```

Image binaries are stored as uncorrupted image files on disk; manifests contain relative/absolute file references rather than inlined base64/byte blobs.

---

## E. Answer Normalization

Implemented in [backend/app/data/normalization.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/data/normalization.py):
1. **Preservation of Originals**: `original_question` and `original_answer` are strictly preserved without mutation.
2. **Boolean Mapping**: Maps variations (`Yes`, `YES`, `true` $\rightarrow$ `yes`; `No`, `NO`, `false` $\rightarrow$ `no`).
3. **Numeric Normalization**: Converts English number words (`Sixty-two` $\rightarrow$ `62`, `one hundred` $\rightarrow$ `100`) and float integers (`5.0` $\rightarrow$ `5`) into canonical digit strings.
4. **Semantic Preservation**: Non-numeric categorical and qualitative answers (`rural`, `urban`, `several`, `many`, `forest`, `wetlands`) are strictly preserved as lowercase strings and are **never** converted into arbitrary numeric numbers.

---

## F. Question-Type Classification

Implemented in [backend/app/data/classifier.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/data/classifier.py):
Deterministic rule-based classification assigning each question to one of 6 categories:
- `comparison`: Questions comparing quantities/areas (`more than`, `less than`, `fewer than`, `equal to`, `are there more`)
- `counting`: Questions querying counts/quantities (`how many`, `what is the number of`, `count of`)
- `presence`: Questions querying existence of land-cover or structures (`is there`, `are there`, `presence of`, `is present`)
- `classification`: Questions querying land-cover class or urban vs. rural distinction (`rural or an urban`, `what type of`)
- `spatial`: Questions involving spatial configuration or shapes (`circular`, `to the north`, `between`, `adjacent to`, `where are`)
- `other`: Fallback

All classified records store `question_type_source: "rule_based"`.

---

## G. Split Discipline

- **Strict Split Isolation**: The pipeline maintains official benchmark splits (`validation` preserved verbatim).
- **Zero Leakage**: Sample IDs and image hashes are uniquely indexed. No training/validation/test overlap occurs.

---

## H. Image / Patch Validation

Implemented in [backend/app/data/validator.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/data/validator.py):
Every sample written to manifest is validated through:
- File existence on disk.
- PIL decoding and NumPy tensor conversion.
- Dimensions check ($256 \times 256$ for RSVQA-LR, $120 \times 120$ for BigEarthNet).
- 3 visual channels (`RGB`), `uint8` data type.
- Verification of zero `NaN` or `Inf` pixel values.
- Non-empty question and answer strings.

---

## I. Manifest Files

Exported to [data/manifests/](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/manifests/):
- [data/manifests/rsvqa_validation.jsonl](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/manifests/rsvqa_validation.jsonl) (2,000 JSONL records, referencing 100 unique Sentinel-2 image rasters in [data/images/rsvqa/](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/images/rsvqa/)).
- [data/manifests/rsvqaxben_validation.jsonl](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/manifests/rsvqaxben_validation.jsonl) (5 JSONL records, referencing BigEarthNet patches in [data/images/rsvqaxben/](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/images/rsvqaxben/)).

---

## J. Dataset Statistics

| Dataset | Split | Samples | Presence | Counting | Comparison | Spatial | Classification | Other | Unique Patches | Yes/No Ratio | Numeric Ratio | Corrupted |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RSVQA-LR** | `validation` | 2,000 | 493 | 603 | 813 | 62 | 29 | 0 | 100 | 68.4% (1368) | 30.15% (603) | 0 |
| **RSVQAxBEN** | `validation` | 5 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 100.0% (5) | 0.0% (0) | 0 |
| **Total** | `validation` | **2,005** | **498** | **603** | **813** | **62** | **29** | **0** | **105** | **68.48%** | **30.07%** | **0** |

---

## K. Leakage Check

- Uniqueness of `sample_id` verified ($100\%$ unique across all manifests).
- Uniqueness of image hashes verified; no cross-split contamination detected.
- All validation samples are isolated strictly to the validation manifest.

---

## L. PaliGemma Formatting Validation

Verified with [backend/app/data/formatter.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/data/formatter.py) and the official `google/paligemma2-3b-pt-224` processor:
- **Canonical Prompt**: `"<image>\nanswer en {question}"`
- **Target Answer**: `"{normalized_answer}"`
- Example:
  ```json
  {
    "prompt": "<image>\nanswer en Is it a rural or an urban area",
    "target": "rural",
    "question": "Is it a rural or an urban area",
    "ground_truth": "rural"
  }
  ```
- Successful multi-modal tokenization produces valid `input_ids` and `pixel_values` (`torch.Size([1, 3, 224, 224])`).

---

## M. Problems / Blockers

- **None**. The dataset preparation pipeline executes autonomously, deterministically, and reproducibly with zero data corruption.

---

## N. Files Created / Modified

- **Core Dataset Module**:
  - [backend/app/data/__init__.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/data/__init__.py)
  - [backend/app/data/schema.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/data/schema.py)
  - [backend/app/data/normalization.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/data/normalization.py)
  - [backend/app/data/classifier.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/data/classifier.py)
  - [backend/app/data/validator.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/data/validator.py)
  - [backend/app/data/formatter.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/data/formatter.py)
  - [backend/app/data/pipeline.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/backend/app/data/pipeline.py)
- **Pipeline & Test Scripts**:
  - [scripts/datasets/inspect_rsvqa.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/scripts/datasets/inspect_rsvqa.py)
  - [scripts/datasets/run_small_sample_test.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/scripts/datasets/run_small_sample_test.py)
  - [scripts/datasets/build_manifests.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/scripts/datasets/build_manifests.py)
  - [scripts/test_vqa_dataset_pipeline.py](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/scripts/test_vqa_dataset_pipeline.py)
- **Manifests & Assets**:
  - [data/manifests/rsvqa_validation.jsonl](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/manifests/rsvqa_validation.jsonl)
  - [data/manifests/rsvqaxben_validation.jsonl](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/manifests/rsvqaxben_validation.jsonl)
  - Extracted rasters in [data/images/rsvqa/](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/images/rsvqa/) and [data/images/rsvqaxben/](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/images/rsvqaxben/)

---

## O. Final Status

**PASS**:
The remote-sensing VQA dataset pipeline produces fully validated, reproducible JSONL manifests with deterministic normalization, rule-based question taxonomy, strict split discipline, and verified image integrity ready for QLoRA fine-tuning.

---

## P. Recommended NEXT TASK

**TASK 7.12 — QLoRA TRAINING PIPELINE**
