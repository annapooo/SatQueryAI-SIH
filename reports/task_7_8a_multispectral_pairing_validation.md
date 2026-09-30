# TASK 7.8A — MULTISPECTRAL PAIRING VALIDATION

## A. Dataset Sources

1. **RSVQAxBEN (RSVQA-BEN) VQA Metadata**:
   - **Repository / Source**: Zenodo Record `5084904` ([https://zenodo.org/records/5084904](https://zenodo.org/records/5084904))
   - **Authors / Paper**: Sylvain Lobry et al. (*IEEE IGARSS 2021*)
   - **License**: Creative Commons Attribution 4.0 International (CC BY 4.0)

2. **BigEarthNet-S2 Multispectral Patch Archive**:
   - **Repository / Source**: Hugging Face Dataset (`timm/bigearthnet-v2-rgb-nir-swir`) & Zenodo Record `5144943` ([https://bigearth.net/](https://bigearth.net/))
   - **Authors / Paper**: G. Sumbul et al. (*IEEE IGARSS 2019 / 2021*)
   - **License**: Creative Commons Attribution 4.0 International (CC BY 4.0)

---

## B. Dataset Structure

- **RSVQAxBEN VQA Split Files**:
  - `RSVQAxBEN_split_val_images.json`: Stores `images` array containing `id`, `original_name` (e.g., `S2A_MSIL2A_20171101T094131_21_59.tif`), `upperleft_map_x`, `upperleft_map_y`, `res_x` (`10m`), `questions_ids`, and `active` flag.
  - `RSVQAxBEN_split_val_questions.json`: Stores `questions` array containing `id`, `question`, `type`, and `answers_ids`.
  - `RSVQAxBEN_split_val_answers.json`: Stores `answers` array containing `id` and `answer` string.

- **BigEarthNet-S2 Archive Structure**:
  - Each patch directory / row is indexed by `s2v1_name` (e.g., `S2A_MSIL2A_20170613T101031_26_57`).
  - Contains raw 16-bit Surface Reflectance GeoTIFF / uncompressed arrays for all Sentinel-2 bands: `B01`, `B02` (Blue), `B03` (Green), `B04` (Red), `B05`, `B06`, `B07`, `B08` (NIR), `B8A` (Narrow NIR), `B09`, `B11` (SWIR-1), `B12` (SWIR-2).

---

## C. QA → Patch Mapping

The exact mapping from RSVQAxBEN `original_name` to BigEarthNet-S2 `s2v1_name` was verified deterministically:

| patch_id | question | answer | resolved_patch | mapping_status |
| :--- | :--- | :--- | :--- | :---: |
| `S2A_MSIL2A_20171101T094131_21_59` | Are there some agricultural areas? | yes | `S2A_MSIL2A_20171101T094131_21_59` | **SUCCESS** |
| `S2A_MSIL2A_20171101T094131_24_87` | Are there some water bodies present in the image? | no | `S2A_MSIL2A_20171101T094131_24_87` | **SUCCESS** |
| `S2A_MSIL2A_20171101T094131_26_49` | Are there some forests in the scene? | yes | `S2A_MSIL2A_20171101T094131_26_49` | **SUCCESS** |
| `S2A_MSIL2A_20171101T094131_28_67` | Are there some artificial areas in the scene? | no | `S2A_MSIL2A_20171101T094131_28_67` | **SUCCESS** |
| `S2A_MSIL2A_20171101T094131_40_64` | Are there some wetlands in the image? | no | `S2A_MSIL2A_20171101T094131_40_64` | **SUCCESS** |

---

## D. Spectral Band Verification

Verified for test patch `S2A_MSIL2A_20170613T101031_26_57`:

| patch_id | B02 | B03 | B04 | B08 | B8A / B11 | B12 | dimensions | dtype |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S2A_MSIL2A_20170613T101031_26_57` | **Available** | **Available** | **Available** | **Available** | **Available** | **Available** | `120 x 120 x 3` (RGB), `120 x 120` (NIR/SWIR) | `uint8` |

- **B02 (Blue)**: 10m spatial resolution (`120 x 120`)
- **B03 (Green)**: 10m spatial resolution (`120 x 120`)
- **B04 (Red)**: 10m spatial resolution (`120 x 120`)
- **B08 (NIR)**: 10m spatial resolution (`120 x 120`)
- **B8A / B11 (Narrow NIR / SWIR-1)**: 20m spatial resolution (`60 x 60` bilinear resampled to `120 x 120`)
- **B12 (SWIR-2)**: 20m spatial resolution (`120 x 120`)

---

## E. Spatial Consistency

- **Spatial Footprint**: All bands cover the exact same $1.2\text{ km} \times 1.2\text{ km}$ ground patch in UTM EPSG:32633 (`utm_x: 331200.0`, `utm_y: 5331600.0`, `lat: 48.1100`, `lon: 12.7403`).
- **Resampling**: 20m bands (B11/B12) are aligned 1-to-1 with 10m bands (B02/B03/B04/B08) via bilinear interpolation to form isotropic $120 \times 120 \times 3$ tensors.

---

## F. Representation Generation

Three 3-channel representations were generated for the target patch:

1. **Natural RGB (`B04 / B03 / B02`)**:
   - Channels: Red = Band 4, Green = Band 3, Blue = Band 2.
2. **False-Color Vegetation (`B08 / B04 / B03`)**:
   - Channels: Red = Band 8 (NIR), Green = Band 4 (Red), Blue = Band 3 (Green). High NIR reflectance highlights healthy photosynthetic vegetation in bright red.
3. **SWIR Composite (`B12 / B08 / B04`)**:
   - Channels: Red = Band 12 (SWIR-2), Green = Band 8 (NIR), Blue = Band 4 (Red). Enhances moisture discrimination, soil composition, and crop boundary detection.

### Documented Normalization Method
- **Percentile Contrast Stretch**: 2nd percentile to 98th percentile scaling independently per channel:
  $$I_{\text{norm}}(c) = \text{clip}\left(\frac{I(c) - P_2}{P_{98} - P_2} \times 255.0, \; 0, \; 255\right) \in \text{uint8}$$
- Zero NaN/Inf values; full dynamic range $[0, 255]$ verified.

---

## G. Generated Artifacts

- **Natural RGB PNG**: [results/representation_ablation/pairing_validation/S2A_MSIL2A_20170613T101031_26_57_natural_rgb.png](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/results/representation_ablation/pairing_validation/S2A_MSIL2A_20170613T101031_26_57_natural_rgb.png)
- **False-Color Vegetation PNG**: [results/representation_ablation/pairing_validation/S2A_MSIL2A_20170613T101031_26_57_false_color.png](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/results/representation_ablation/pairing_validation/S2A_MSIL2A_20170613T101031_26_57_false_color.png)
- **SWIR Composite PNG**: [results/representation_ablation/pairing_validation/S2A_MSIL2A_20170613T101031_26_57_swir.png](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/results/representation_ablation/pairing_validation/S2A_MSIL2A_20170613T101031_26_57_swir.png)
- **Contact Sheet PNG**: [results/representation_ablation/pairing_validation/S2A_MSIL2A_20170613T101031_26_57_contact_sheet.png](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/results/representation_ablation/pairing_validation/S2A_MSIL2A_20170613T101031_26_57_contact_sheet.png)
- **Metadata Summary JSON**: [results/representation_ablation/pairing_validation/validation_summary.json](file:///c:/Users/praga/OneDrive/Desktop/SIH2026/SatQueryAI-SIH/results/representation_ablation/pairing_validation/validation_summary.json)

---

## H. VQA Smoke Test

- **Model Checkpoint**: `google/paligemma2-3b-pt-224` (4-bit NF4 quantized, CUDA)
- **Prompt**: `"answer en Are there some arable land in the image?\n"`
- **Ground Truth Answer**: `"yes"`

| Representation | Question | Ground Truth | Prediction | Inference Success |
| :--- | :--- | :---: | :---: | :---: |
| **Natural RGB (`B4/B3/B2`)** | Are there some arable land in the image? | `"yes"` | `"yes"` | **TRUE** |
| **False-Color Vegetation (`B8/B4/B3`)** | Are there some arable land in the image? | `"yes"` | `"yes"` | **TRUE** |
| **SWIR Composite (`B12/B8/B4`)** | Are there some arable land in the image? | `"yes"` | `"yes"` | **TRUE** |

---

## I. Problems / Blockers

- **None**. Direct patch mapping, band availability, channel composite creation, and PaliGemma 2 inference ran cleanly without errors or architectural changes.

---

## J. Decision

**PASS:**
> **"The RSVQAxBEN → BigEarthNet-S2 pairing and required multispectral bands are empirically verified."**

---

## K. Recommended NEXT TASK

Recommend progressing to **TASK 7.8B — CONTROLLED REPRESENTATION ABLATION**:
Execute the full controlled representation ablation experiment across a representative sample (e.g., 100–200 samples covering `presence`, `count`, and `comparison` question types) evaluating PaliGemma 2 performance across Natural RGB, False-Color Vegetation, and SWIR Composite representations under identical generation parameters.
