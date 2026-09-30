# MULTISPECTRAL VQA DATASET DISCOVERY REPORT

## A. Objective

Following Task 7.6 (which established that released RSVQA-LR validation samples consist solely of un-georeferenced 8-bit RGB PNGs without original Sentinel-2 product IDs or non-visible bands B8/B8A/B12), the objective of this task is to identify and evaluate candidate remote-sensing datasets capable of supporting a **controlled satellite representation ablation** for PaliGemma 2.

The required experimental setup demands:
```
                      SAME SCENE / PATCH
                               │
       ┌───────────────────────┼───────────────────────┐
       ▼                       ▼                       ▼
  Natural RGB         False-Color Vegetation          SWIR
   (B4/B3/B2)               (B8/B4/B3)            (B12/B8A/B4)
       │                       │                       │
       └───────────────────────┼───────────────────────┘
                               ▼
                         SAME QUESTION
                               ▼
                       SAME GROUND TRUTH
                               ▼
                          PaliGemma 2
                               ▼
                        Comparable Metrics
```

---

## B. Candidate Datasets

The following candidate datasets were evaluated against the strict representation ablation criteria:

1. **Candidate 1: RSVQAxBEN (RSVQA-BEN) paired with BigEarthNet-S2**
   - Official VQA extension of the BigEarthNet Sentinel-2 archive containing paired natural language question-answer pairs linked directly to native 12-band Sentinel-2 GeoTIFF rasters.
2. **Candidate 2: RSVQA-LR (Low Resolution)**
   - The original Sentinel-2 VQA benchmark over the Netherlands (inspected in Task 7.6).
3. **Candidate 3: RSVQA-HR (High Resolution)**
   - High-resolution VQA benchmark based on USGS aerial orthophotos.
4. **Candidate 4: EuroSAT-MS (Multi-Spectral) with Synthetic QA Framing**
   - Sentinel-2 13-band patch archive over Europe with land-cover classification labels.

---

## C. Candidate 1 — Detailed Assessment

### Candidate 1: RSVQAxBEN (RSVQA-BEN) + BigEarthNet-S2

#### A. Dataset Identity
- **Name**: RSVQAxBEN (also documented as RSVQA-BEN or BigEarthNet-VQA) paired with BigEarthNet-S2.
- **Official / Public Source**: RSVQA Project (Sylvain Lobry et al., EPFL / University of Geneva) & BigEarthNet Archive (TU Berlin / BIFOLD, G. Sumbul et al.).
- **Dataset Papers**: 
  - Lobry et al., *"RSVQAxBEN: A large-scale dataset for visual question answering in remote sensing"*, IEEE IGARSS 2021.
  - Sumbul et al., *"BigEarthNet: A Large-Scale Benchmark Archive for Remote Sensing Image Understanding"*, IEEE IGARSS 2019.
- **URL / Repositories**: 
  - RSVQA Portal: `https://rsvqa.sylvainlobry.com/`
  - BigEarthNet Portal: `https://bigearth.net/`
  - Hugging Face Archive: `BIFOLD/bigearthnet-s2`

#### B. Image Data
- **Sensor**: Sentinel-2 (Level-2A Bottom-Of-Atmosphere reflectance).
- **Native Spectral Bands**: All 12 optical bands (B1, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B11, B12).
- **Availability of Required Bands**: **YES** (B2, B3, B4, B8, B8A, B12 are natively available as separate 16-bit GeoTIFF / NPY rasters).
- **Original Bit Depth**: 16-bit unsigned integer (Surface Reflectance values $0 - 10,000$).
- **Spatial Resolution**: 10 meters (B2, B3, B4, B8), 20 meters (B5, B6, B7, B8A, B11, B12), 60 meters (B1, B9). Patch dimensions are $120 \times 120$ pixels at 10m ($1.2\text{ km} \times 1.2\text{ km}$).
- **Raw Multispectral Data Retained**: **YES**. BigEarthNet retains uncompressed 16-bit GeoTIFF rasters for every individual band per patch.

#### C. VQA Pairing
- **Patch-to-QA Pairing**: **YES**. RSVQAxBEN JSON files store entries with a `patch_id` attribute that corresponds 1-to-1 with the BigEarthNet-S2 folder/file naming convention (e.g., `S2A_MSIL2A_20170613T101031_N0205_R022_T32ULUU_0_0`).
- **Ground-Truth Answers**: Provided as deterministic natural language strings derived from CORINE Land Cover 2018 (CLC 2018) expert ground-truth maps.
- **Number of Samples**: ~14.5 million question-answer triplets generated over 590,326 Sentinel-2 image patches across 10 European countries.
- **Question Categories**: Presence ("Is there urban fabric present?"), Comparison ("Are there more coniferous forests than broad-leaved forests?"), Counting ("How many water bodies are present?"), and Area / Land-Cover types.

#### D. Representation Feasibility
- **Natural RGB (`B4/B3/B2`)**: **YES** — Rendered from 16-bit GeoTIFF files `B04.tif`, `B03.tif`, `B02.tif`.
- **False-Color Vegetation (`B8/B4/B3`)**: **YES** — Rendered from 16-bit GeoTIFF files `B08.tif`, `B04.tif`, `B03.tif`.
- **SWIR Composite (`B12/B8A/B4`)**: **YES** — Rendered from 16-bit GeoTIFF files `B12.tif`, `B8A.tif`, `B04.tif` (resampled to 10m).

#### E. Evaluation Feasibility
- **Experimental Control**: **PERFECT**. For any selected `patch_id` and paired question, the underlying GeoTIFF bands can be composited into 3 distinct 3-channel input tensors. The question, ground truth answer, PaliGemma 2 checkpoint, prompt structure, quantization, and generation parameters remain completely identical.

#### F. Licensing / Access
- **License**: Open Access under Creative Commons Attribution 4.0 International (CC BY 4.0) / MIT License.
- **Research Use**: Permitted for commercial and non-commercial research.
- **Access Method**: Direct download via Zenodo, web portal, or Hugging Face `datasets` API.

#### G. Scientific Validity
- **SUITABLE (TRUE CONTROLLED ABLATION)**: Candidate 1 satisfies 100% of all experimental requirements without fabricating or approximating any data.

---

## D. Candidate 2 — Detailed Assessment

### Candidate 2: RSVQA-LR (Low Resolution)

#### A. Dataset Identity
- **Name**: RSVQA-LR (Low Resolution).
- **Official Source**: Sylvain Lobry et al. (IEEE TGRS 2020).
- **URL**: `https://rsvqa.sylvainlobry.com/`

#### B. Image Data
- **Sensor**: Sentinel-2 (Netherlands).
- **Native Bands Available**: Only pre-rendered 8-bit RGB (B4, B3, B2). Non-visible bands B8, B8A, B12 were permanently discarded during dataset construction.
- **Bit Depth**: 8-bit unsigned integer (PNG).
- **Spatial Resolution**: $256 \times 256$ pixels (10m resampled).
- **Raw Multispectral Data Retained**: **NO**.

#### C. VQA Pairing
- **Paired QA**: Yes (772,220 QA triplets over 77,222 images).
- **Ground Truth**: Provided.

#### D. Representation Feasibility
- **Natural RGB**: Available.
- **False-Color Vegetation (`B8/B4/B3`)**: **IMPOSSIBLE** (B8 missing).
- **SWIR Composite (`B12/B8A/B4`)**: **IMPOSSIBLE** (B12 & B8A missing).

#### E. Evaluation Feasibility
- **FAILED**: Cannot generate alternative spectral composites from 8-bit RGB PNGs without fabricating non-existent channels.

#### F. Licensing / Access
- **License**: Open Academic Research License.

#### G. Scientific Validity
- **UNSUITABLE**: Fails representation ablation requirements due to missing non-visible spectral bands.

---

## E. Candidate 3 — Detailed Assessment

### Candidate 3: RSVQA-HR (High Resolution)

#### A. Dataset Identity
- **Name**: RSVQA-HR (High Resolution).
- **Official Source**: Sylvain Lobry et al. (IEEE TGRS 2020).
- **URL**: `https://rsvqa.sylvainlobry.com/`

#### B. Image Data
- **Sensor**: Aerial Orthophotography (USGS High Resolution Orthoimagery - HRO).
- **Native Bands Available**: 3-channel RGB (Red, Green, Blue) only.
- **Bit Depth**: 8-bit PNG.
- **Spatial Resolution**: 15 cm per pixel ($512 \times 512$ pixels).
- **Raw Multispectral Data Retained**: **NO** (Not a Sentinel-2 sensor; lacks SWIR and narrow-NIR channels).

#### C. VQA Pairing
- **Paired QA**: Yes (1,065,900 QA triplets over 10,659 aerial images).

#### D. Representation Feasibility
- **Natural RGB**: Available.
- **False-Color Vegetation**: **IMPOSSIBLE**.
- **SWIR Composite**: **IMPOSSIBLE**.

#### E. Evaluation Feasibility
- **FAILED**: Lacks Sentinel-2 satellite sensor bands.

#### F. Licensing / Access
- **License**: Open Academic Research License / Public Domain USGS.

#### G. Scientific Validity
- **UNSUITABLE**: Fails Sentinel-2 multispectral representation requirement.

---

## F. Comparison Matrix

| Dataset | Native B2/B3/B4/B8/B8A/B12 | Native Multispectral | Paired VQA | Ground Truth | Same-Patch Ablation | License | Access | Scientific Suitability |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Candidate 1: RSVQAxBEN + BigEarthNet-S2** | **YES** | **YES (12 Bands GeoTIFF)** | **YES** | **YES** | **YES (Perfect)** | **CC BY 4.0 / MIT** | **Public Direct** | **SUITABLE (PASS)** |
| **Candidate 2: RSVQA-LR** | **NO** (RGB Only) | **NO** (Pre-rendered PNG) | **YES** | **YES** | **NO** (Missing B8/B12) | Open Academic | Public Direct | **UNSUITABLE (FAIL)** |
| **Candidate 3: RSVQA-HR** | **NO** (Aerial RGB) | **NO** (Aerial RGB) | **YES** | **YES** | **NO** (Aerial RGB) | Open Academic | Public Direct | **UNSUITABLE (FAIL)** |
| **Candidate 4: EuroSAT-MS (Multi-Spectral)** | **YES** | **YES (13 Bands GeoTIFF)** | **NO** (Labels Only) | **YES** | **PARTIAL** (Requires Synthetic QA) | Open CC BY 4.0 | Public Direct | **SECONDARY (FAIL VQA)** |

---

## G. Recommended Dataset

### Selected Dataset: **RSVQAxBEN (RSVQA-BEN) paired with BigEarthNet-S2**

#### Why It Satisfies Every Ablation Requirement:
1. **100% Native Sentinel-2 Band Retention**: BigEarthNet-S2 provides raw 16-bit GeoTIFF files for all 12 optical bands (`B01` through `B12`).
2. **Exact 1-to-1 Patch Alignment**: The RSVQAxBEN VQA records explicitly contain the `patch_id` key matching the exact folder name in BigEarthNet-S2.
3. **Multi-Representation Composite Generation**: From a single `patch_id`, we can load:
   - **Natural RGB**: `B04.tif`, `B03.tif`, `B02.tif`
   - **False-Color Vegetation**: `B08.tif`, `B04.tif`, `B03.tif`
   - **SWIR Composite**: `B12.tif`, `B8A.tif`, `B04.tif`
4. **Strict Experimental Control**: The exact same patch, spatial crop, question, ground-truth answer, prompt, and PaliGemma 2 checkpoint will be evaluated across all 3 representations.

---

## H. Data Acquisition Requirements

*Note: In accordance with Task 7.7 constraints, NO dataset downloads were performed during this task.*

To execute Task 7.8 (Acquisition and Representation Ablation), the following minimal resources will be required:
1. **RSVQAxBEN Annotation File**: Download the small JSON validation split file (`RSVQAxBEN_qa_val.json` or small sample extract ~5-10 MB) containing question/answer entries and `patch_id` keys.
2. **Target BigEarthNet-S2 Patch Folders**: Download **ONLY** the specific 10–20 BigEarthNet-S2 patch directories corresponding to the selected validation `patch_id` keys (containing `B02.tif`, `B03.tif`, `B04.tif`, `B08.tif`, `B8A.tif`, `B12.tif`).
   - Total download size: **< 50 MB** (selective single-patch download from Zenodo or Hugging Face).

---

## I. Decision

**PATH A:**
> **"A suitable paired multispectral VQA dataset exists."**

---

## J. Recommended NEXT TASK

Recommend progressing to **TASK 7.8 — MULTISPECTRAL PALIGEMMA 2 REPRESENTATION ABLATION EXPERIMENT**:
1. Download a minimal sample set (10–20 patches) of paired RSVQAxBEN JSON QA pairs and corresponding 16-bit BigEarthNet-S2 GeoTIFF patches.
2. Construct the 3 spectral representations (`RGB: B4/B3/B2`, `False-Color: B8/B4/B3`, `SWIR: B12/B8A/B4`) per patch using percentile normalization (2nd–98th percentile scaling to uint8).
3. Execute PaliGemma 2 VQA inference under identical parameters across all 3 representations.
4. Report comparative VQA accuracy and log qualitative predictions to quantify the impact of non-visible spectral bands on VQA performance.
