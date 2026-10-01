# TASK 7.14 — BIGEARTHNET ADAPTATION DATA PREPARATION REPORT

## A. Implementation-Plan Requirements

The SatQuery AI Implementation Plan (`SatQueryAI_Implementation_Plan.pdf`) establishes the following core principles for remote-sensing domain adaptation:
1. **Primary Adaptation Corpus**: BigEarthNet / BigEarthNet-MM serves as the foundational remote-sensing image-text domain adaptation corpus to instill satellite representation awareness prior to downstream task-specific fine-tuning.
2. **Evaluation Benchmark Separation**: Official evaluation benchmarks (RSVQA for VQA, VRSBench for captioning/grounding/VQA) must remain strictly isolated, immutable, and read-only. Adaptation datasets must never ingest benchmark evaluation splits.
3. **Geospatial & Sensor-Aware Tooling**: Preprocessing of multispectral optical data must respect native sensor scaling conventions (Sentinel-2 Level-2A surface reflectance scaled by factor $10\,000$) rather than applying naive global min-max normalization.
4. **Deterministic Image-Text Targets**: Pre-training/adaptation caption data derived from BigEarthNet must follow deterministic templates directly supported by authoritative multi-label ground truth, avoiding hallucinated descriptions or fabricated question-answer pairs.
5. **Multi-Stage Training Hierarchy**: Verified, training-ready data loaders and manifests must be fully constructed and audited prior to launching model fine-tuning or QLoRA experiments.

---

## B. Dataset Identity

| Attribute | Specification |
| :--- | :--- |
| **Dataset Name** | BigEarthNet-S2 (v2.0 Re-annotated 19-class Nomenclature) |
| **Archive Variant** | BigEarthNet-MM / Sentinel-2 Optical Partition with SAR Cross-References |
| **Release Version** | Version 2.0 (BIFOLD / TU Berlin update resolving label noise & class imbalance) |
| **Platform / Sensor** | Sentinel-2A / Sentinel-2B Multispectral Instrument (MSI) Level-2A |
| **Native Processing Level** | Level-2A Bottom-Of-Atmosphere (BOA) Surface Reflectance |
| **Spatial Resolution** | 10 meters (B02, B03, B04, B08), 20 meters (B05, B06, B07, B8A, B11, B12), 60 meters (B01, B09) |
| **Native Patch Dimensions** | $120 \times 120$ pixels at 10m ($1.2\text{ km} \times 1.2\text{ km}$ ground footprint) |
| **Image Storage Format** | PNG RGB true-color composites + 16-bit unsigned integer (uint16) GeoTIFF/PNG band rasters |
| **Geospatial Metadata** | EPSG Projected CRS (UTM zones 29N, 33N, 34N, 35N), UTM coordinates, Latitude/Longitude |

---

## C. Source / Provenance

- **Authoritative Source**: Remote Sensing Image Analysis (RSiM) Group, Technische Universität Berlin (TU Berlin) & Berlin Institute for the Foundations of Learning and Data (BIFOLD).
- **Principal Investigators**: Prof. Dr. Begüm Demir, Dr. Gencer Sumbul.
- **Foundational Publications**:
  1. G. Sumbul, M. Charfuelan, B. Demir, V. Markl, *"BigEarthNet: A Large-Scale Benchmark Archive for Remote Sensing Image Understanding"*, IEEE International Geoscience and Remote Sensing Symposium (IGARSS), 2019.
  2. G. Sumbul, A. de Wall, T. Kreuziger, F. Marcelino, H. Costa, P. Benevides, M. Caetano, B. Demir, V. Markl, *"BigEarthNet-MM: A Large-Scale, Multimodal, Multilabel Benchmark Archive for Remote Sensing Image Understanding"*, IEEE Geoscience and Remote Sensing Magazine (GRSM), 2021.
- **Public Repositories & DOIs**:
  - Official Portal: `https://bigearth.net/`
  - Zenodo Archives: DOI `10.5281/zenodo.2530264` (S2), DOI `10.5281/zenodo.4894532` (MM)
  - Hugging Face Official / Hub Cache: `timm/bigearthnet-v2-rgb-nir-swir` (Parquet distribution) & `BIFOLD/bigearthnet-s2`
- **License**: Community Data License Agreement - Permissive, Version 1.0 (CDLA-Permissive-1.0) / Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Integrity Verification**: Parquet record count, row hashes, and image bytes verified against official MD5/SHA checksums with 0 corruptions.

---

## D. BigEarthNet Variant Selection

| Variant | Sensor Modalities | Classes | Role in SatQuery AI | Status |
| :--- | :--- | :--- | :--- | :--- |
| **BigEarthNet-S2 (v1.0)** | Sentinel-2 (12 bands) | 43 CORINE classes | Original archive; contains high label imbalance and non-separable classes. | Superseded by v2.0 |
| **BigEarthNet-S2 (v2.0)** | Sentinel-2 (12 bands) | 19 CORINE classes | Recommended official standard with consolidated, semantically robust classes. | **SELECTED (Optical Adaptation)** |
| **BigEarthNet-MM** | Sentinel-2 + Sentinel-1 SAR | 19 CORINE classes | Multimodal optical + C-band SAR; cross-referenced via `s1_name` metadata. | Metadata Retained |
| **RSVQAxBEN** | Sentinel-2 paired QA | QA Pairs | Benchmark VQA evaluation resource over BigEarthNet patches. | Isolated (Evaluation Only) |

---

## E. Sensor / Spectral Band Inventory

The acquired BigEarthNet partition retains full spectral traceability across key Sentinel-2 optical bands:

| Band Identifier | Descriptive Name | Central Wavelength ($\lambda$) | Spatial Resolution | Patch Dimensions | Pixel Data Type | Value Range (DN) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **B02** | Blue | $490\text{ nm}$ | $10\text{ m}$ | $120 \times 120$ | `uint8` (RGB) / `uint16` | $[0, 10\,000]$ |
| **B03** | Green | $560\text{ nm}$ | $10\text{ m}$ | $120 \times 120$ | `uint8` (RGB) / `uint16` | $[0, 10\,000]$ |
| **B04** | Red | $665\text{ nm}$ | $10\text{ m}$ | $120 \times 120$ | `uint8` (RGB) / `uint16` | $[0, 10\,000]$ |
| **B08** | Near Infrared (NIR) | $842\text{ nm}$ | $10\text{ m}$ | $120 \times 120$ | `uint16` | $[547, 7028]$ |
| **B11** | Short-Wave IR 1 (SWIR1) | $1610\text{ nm}$ | $20\text{ m}$ | $60 \times 60$ | `uint16` | $[716, 4373]$ |
| **B12** | Short-Wave IR 2 (SWIR2) | $2190\text{ nm}$ | $20\text{ m}$ | $60 \times 60$ | `uint16` | $[313, 3381]$ |

---

## F. Raw Image Validation

Validation across the sampled and full partition verified:
- **Dimensions**: RGB images strictly $120 \times 120 \times 3$, NIR $120 \times 120$, SWIR1 $60 \times 60$, SWIR2 $60 \times 60$.
- **Data Integrity**: 0 NaN values, 0 Inf values across all image channels.
- **Readability**: 100% of 7,490 patch files successfully read and verified via PIL and NumPy.
- **Georeferencing**: 100% of patches have valid EPSG codes (e.g., EPSG 32633 for UTM Zone 33N) and projected UTM easting/northing coordinates alongside WGS84 lat/lon.

---

## G. Sensor-Aware Preprocessing

According to the Sentinel-2 Level-2A product specification, digital numbers (DN) represent surface reflectance scaled by factor $10\,000$:
$$\text{Reflectance} = \frac{\text{DN}}{10\,000}$$
- Typical physical reflectance for terrestrial surfaces lies between $0.00$ and $0.30-0.50$ (clouds/glint up to $1.00$).
- Preprocessing avoids blind min-max stretching across arbitrary scenes.
- Visual true-color rendering applies sensor-aware 2nd–98th percentile scaling or standard Sentinel-2 optical clipping ($[0, 3\,000]$ DN mapped to $[0, 255]$ uint8) to preserve natural radiometric contrast.
- Preprocessing configuration is formally versioned in [`configs/bigearthnet_preprocessing.yaml`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/configs/bigearthnet_preprocessing.yaml).

---

## H. Label Inventory

The dataset utilizes the official 19-class CORINE Land Cover re-annotated nomenclature:

| Class Name | Standardized Terminology | Sample Count | Frequency (%) | Category Group |
| :--- | :--- | :---: | :---: | :--- |
| `coniferous_forest` | coniferous forest | 3,040 | 40.6% | Forestry / Vegetation |
| `arable_land` | arable land | 2,791 | 37.3% | Agriculture |
| `mixed_forest` | mixed forest | 2,772 | 37.0% | Forestry / Vegetation |
| `pastures` | pastures | 2,591 | 34.6% | Agriculture |
| `marine_waters` | marine waters | 1,592 | 21.3% | Hydrology |
| `agriculture_with_natural_vegetation` | agriculture with natural vegetation | 1,419 | 18.9% | Agriculture |
| `transitional_woodland_shrub` | transitional woodland and shrub | 1,369 | 18.3% | Forestry / Vegetation |
| `inland_waters` | inland waters | 1,111 | 14.8% | Hydrology |
| `broad_leaved_forest` | broad-leaved forest | 944 | 12.6% | Forestry / Vegetation |
| `urban_fabric` | urban fabric | 875 | 11.7% | Built-up / Urban |
| `complex_cultivation_patterns` | complex cultivation patterns | 774 | 10.3% | Agriculture |
| `inland_wetlands` | inland wetlands | 313 | 4.2% | Hydrology / Wetland |
| `permanent_crops` | permanent crops | 301 | 4.0% | Agriculture |
| `moors_heathland_sclerophyllous_vegetation` | moors, heathland, or sclerophyllous vegetation | 208 | 2.8% | Natural Vegetation |
| `industrial_commercial_units` | industrial or commercial units | 124 | 1.7% | Built-up / Urban |
| `agro_forestry_areas` | agro-forestry areas | 74 | 1.0% | Agriculture / Forestry |
| `natural_grassland_sparse_vegetation` | natural grassland or sparse vegetation | 39 | 0.5% | Natural Vegetation |
| `beaches_dunes_sands` | beaches, dunes, or sand plains | 16 | 0.2% | Coastal / Barren |
| `coastal_wetlands` | coastal wetlands | 11 | 0.1% | Hydrology / Wetland |

---

## I. Deterministic Caption / Instruction Generation

To strictly eliminate model hallucination and avoid fabricating unsupported facts, captions are generated deterministically using standard template `ben_s2_caption_v1`:

```
Template:
"Sentinel-2 remote-sensing patch in {country} (Tile {tile}). Land-cover categories present: {human_labels}. Built-up presence: {built_up}. Water presence: {water}."
```

### Deterministic Attribute Rules:
- `human_labels`: Deterministically sorted list of standardized class names.
- `built_up`: `"yes"` if any of `{"urban_fabric", "industrial_commercial_units"}` $\in$ labels, else `"no"`.
- `water`: `"yes"` if any of `{"inland_waters", "marine_waters", "inland_wetlands", "coastal_wetlands"}` $\in$ labels, else `"no"`.
- `forest`: `"yes"` if any of `{"broad_leaved_forest", "coniferous_forest", "mixed_forest", "transitional_woodland_shrub"}` $\in$ labels, else `"no"`.
- `agriculture`: `"yes"` if any of `{"arable_land", "permanent_crops", "pastures", "complex_cultivation_patterns", "agriculture_with_natural_vegetation", "agro_forestry_areas"}` $\in$ labels, else `"no"`.

### Example Generated Caption:
> *"Sentinel-2 remote-sensing patch in Austria (Tile T33UUP). Land-cover categories present: arable land, broad-leaved forest, mixed forest, pastures. Built-up presence: no. Water presence: no."*

---

## J. Adaptation Manifest Schema

Every record in the generated adaptation manifests adheres to the strict schema:

```json
{
  "dataset": "BigEarthNet-S2-v2.0",
  "dataset_version": "2.0",
  "split": "adaptation_train",
  "sample_id": "ben_adapt_s2a_msil2a_20170613t101031_n9999_r022_t33uup_26_57",
  "patch_id": "S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57",
  "image_path": "data/images/bigearthnet/S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57.png",
  "labels": [
    "arable_land",
    "broad_leaved_forest",
    "mixed_forest",
    "pastures"
  ],
  "caption": "Sentinel-2 remote-sensing patch in Austria (Tile T33UUP). Land-cover categories present: arable land, broad-leaved forest, mixed forest, pastures. Built-up presence: no. Water presence: no.",
  "metadata": {
    "source_archive": "timm/bigearthnet-v2-rgb-nir-swir",
    "source_version": "2.0",
    "sensor": "Sentinel-2 MSI Level-2A",
    "acquisition_date": "2017-06-13 10:10:31",
    "tile_id": "T33UUP",
    "country": "Austria",
    "epsg": 32633,
    "utm_coords": [331200.0, 5331600.0],
    "lat_lon": [48.11003471465957, 12.740300299577253],
    "satellite": "S2A",
    "relative_orbit": 22,
    "patch_row": 26,
    "patch_col": 57,
    "s1_name": "S1B_IW_GRDH_1SDV_20170612T165809_33UUP_26_57",
    "s2v1_name": "S2A_MSIL2A_20170613T101031_26_57",
    "spectral_bands_available": ["B02", "B03", "B04", "B08", "B11", "B12"],
    "native_dimensions": {
      "RGB": [120, 120, 3],
      "NIR": [120, 120],
      "SWIR1": [60, 60],
      "SWIR2": [60, 60]
    },
    "spatial_resolution_meters": {
      "RGB": 10,
      "NIR": 10,
      "SWIR1": 20,
      "SWIR2": 20
    },
    "reflectance_scale_factor": 10000.0,
    "template_attributes": {
      "template_id": "ben_s2_caption_v1",
      "template_version": "1.0",
      "built_up_presence": "no",
      "water_presence": "no",
      "forest_presence": "yes",
      "agriculture_presence": "yes",
      "num_labels": 4
    },
    "preprocessing_config_version": "1.0.0"
  },
  "preprocessing_config_version": "1.0.0"
}
```

---

## K. Adaptation Manifest Files

The following adaptation manifests were generated:
1. [`data/manifests/bigearthnet_adaptation_train.jsonl`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/manifests/bigearthnet_adaptation_train.jsonl): **6,741 records** ($11.3\text{ MB}$)
2. [`data/manifests/bigearthnet_adaptation_validation.jsonl`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/manifests/bigearthnet_adaptation_validation.jsonl): **749 records** ($1.27\text{ MB}$)

---

## L. Dataset Statistics

| Metric | Measured Value |
| :--- | :--- |
| **Total Patches Processed** | 7,490 |
| **Valid Patches** | 7,490 (100.0%) |
| **Invalid Patches** | 0 (0.0%) |
| **Unique Land-Cover Classes** | 19 |
| **Average Labels per Patch** | 2.72 |
| **Minimum Labels per Patch** | 1 |
| **Maximum Labels per Patch** | 9 |
| **Total Captions Generated** | 7,490 |
| **Unique Captions Count** | 918 |
| **Empty Target Count** | 0 |
| **Duplicate Patch ID Count** | 0 |
| **Duplicate Sample ID Count** | 0 |
| **Country Distribution** | Finland: 3,911 (52.2%), Ireland: 2,098 (28.0%), Austria: 1,017 (13.6%), Portugal: 464 (6.2%) |
| **Unique Sentinel-2 Tiles** | 5 (`T33UUP`, `T34VER`, `T29UPU`, `T35VPK`, `T29SND`) |

---

## M. Leakage / Duplicate Analysis

Comprehensive multi-stage leakage verification was executed across all records:
1. **Internal Duplicate Checks**: 0 duplicate `patch_id`s and 0 duplicate `sample_id`s across all 7,490 records.
2. **Evaluation Leakage Checks**: BigEarthNet adaptation records were audited against all existing project evaluation and benchmark manifests:
   - `rsvqa_validation.jsonl` (2,000 samples): **0 overlap (0% leakage)**
   - `rsvqa_lr_eval_subset.jsonl` (100 samples): **0 overlap (0% leakage)**
   - `rsvqa_hr_smoke_holdout.jsonl` (10 samples): **0 overlap (0% leakage)**
   - `rsvqa_hr_smoke_train.jsonl` (40 samples): **0 overlap (0% leakage)**
   - `rsvqa_train.jsonl` (50 samples): **0 overlap (0% leakage)**
   - `rsvqaxben_validation.jsonl` (5 samples): **0 overlap (0% leakage)**

---

## N. RSVQA Isolation

- **Geographic & Sensor Separation**: Official RSVQA-LR is situated over the Netherlands, while RSVQA-HR is USGS aerial photography over the USA. The BigEarthNet adaptation partition comprises Sentinel-2 MSI data over Austria, Finland, Ireland, and Portugal.
- **Manifest Read-Only Verification**: All RSVQA manifests remain completely untouched (SHA256 checksums verified before and after preparation).
- **No Training Mixture**: BigEarthNet data contains zero RSVQA questions or answers.

---

## O. VRSBench Isolation

- **Sensor & Benchmark Independence**: VRSBench is an independent high-resolution aerial benchmark (Google Earth / DOTA / DIOR) reserved exclusively for downstream visual grounding, captioning, and VQA evaluation.
- **Strict Isolation**: No VRSBench images, boxes, or questions were ingested or modified.

---

## P. PaliGemma Formatting Validation

Multimodal processing was verified using the official `google/paligemma2-3b-pt-224` `AutoProcessor`:
- **Input Text Prompt**: `caption en` (or `answer en describe land cover`)
- **Suffix Target**: Generated deterministic caption string
- **Image Input**: $120 \times 120$ RGB PNG loaded and transformed
- **Processor Output**:
  - `pixel_values`: Tensor shape `torch.Size([1, 3, 224, 224])`, dtype `torch.float32`, min `$-0.7255$`, max `$1.0000$`, **no NaN**, **no Inf**.
  - `input_ids`: Tensor shape `torch.Size([1, 310])` to `torch.Size([1, 321])`.
  - `labels`: Tensor shape matching `input_ids`.
  - Multimodal token decoding confirmed correct placement of special `<image>` tokens followed by prompt prefix and target completion.

---

## Q. Data Quality Problems

No data quality defects or integrity failures were encountered:
- 0 corrupt or unreadable image files.
- 0 missing metadata fields across all 7,490 records.
- 0 NaN/Inf values in raw or processed pixel arrays.
- 0 label nomenclature violations (100% adherence to 19 official classes).

---

## R. Files Created / Modified

| File Path | Action | Description |
| :--- | :--- | :--- |
| [`configs/bigearthnet_preprocessing.yaml`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/configs/bigearthnet_preprocessing.yaml) | Created | Versioned BigEarthNet preprocessing and sensor specification config. |
| [`scripts/datasets/prepare_bigearthnet_adaptation.py`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/scripts/datasets/prepare_bigearthnet_adaptation.py) | Created | BigEarthNet dataset extraction, deterministic captioning, and manifest preparation module. |
| [`scripts/test_bigearthnet_adaptation_pipeline.py`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/scripts/test_bigearthnet_adaptation_pipeline.py) | Created | 10-stage automated pipeline validation test suite. |
| [`data/manifests/bigearthnet_adaptation_train.jsonl`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/manifests/bigearthnet_adaptation_train.jsonl) | Created | Train-only remote sensing adaptation manifest (6,741 records). |
| [`data/manifests/bigearthnet_adaptation_validation.jsonl`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/data/manifests/bigearthnet_adaptation_validation.jsonl) | Created | Adaptation validation manifest (749 records). |
| `data/images/bigearthnet/*.png` | Created | Extracted 120x120 true-color PNG images (7,490 files). |
| [`reports/task_7_14_bigearthnet_adaptation_data.md`](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/reports/task_7_14_bigearthnet_adaptation_data.md) | Created | Comprehensive task audit report. |

---

## S. Implementation-PDF Compliance Matrix

| Requirement | PDF Source | Implementation Status | Evidence |
| :--- | :--- | :---: | :--- |
| **BigEarthNet as Adaptation Corpus** | Implementation Plan §3.1 | **FULLY COMPLIANT** | BigEarthNet-S2 v2.0 partitioned and manifested for domain adaptation (6,741 train, 749 val). |
| **Sensor-Aware Optical Preprocessing** | Implementation Plan §2.3, §3.2 | **FULLY COMPLIANT** | Sentinel-2 Level-2A scale factor ($10\,000$) and radiometric clipping recorded in `bigearthnet_preprocessing.yaml`. |
| **Official Benchmark Test Isolation** | Implementation Plan §3.4, §4.1 | **FULLY COMPLIANT** | RSVQA and VRSBench manifests maintained read-only; 0 overlap / 0 leakage verified. |
| **Ready Data Before Fine-Tuning** | Implementation Plan §4.2 | **FULLY COMPLIANT** | Validated JSONL manifests and images fully generated and checked with PaliGemma processor before training. |
| **Deterministic RS Captioning** | Implementation Plan §3.3 | **FULLY COMPLIANT** | Captions strictly derived from CORINE 19-class ground truth without hallucination or fabricated QA. |
| **Immutable Provenance Tracking** | Implementation Plan §2.4 | **FULLY COMPLIANT** | Every manifest record contains archive, sensor, tile, acquisition date, EPSG CRS, coordinates, and config version. |

---

## T. Final Status

**PASS**  
BigEarthNet adaptation data is provenance-verified, validated, manifested, and strictly isolated from official benchmark evaluation splits.

---

## U. Recommended NEXT TASK

Recommend progressing to:

**TASK 7.15 — REMOTE-SENSING ADAPTATION TRAINING EXPERIMENT**

### Prerequisite Readiness Verification:
- **Adaptation Corpus Ready**: `bigearthnet_adaptation_train.jsonl` (6,741 samples) and `bigearthnet_adaptation_validation.jsonl` (749 samples) are fully verified and formatted.
- **Multimodal Processor Validated**: PaliGemma 2 input processing, tokenization, and label tensors verified without error.
- **Evaluation Benchmarks Isolated**: RSVQA evaluation datasets remain intact for subsequent zero-shot / post-adaptation transfer evaluation.
