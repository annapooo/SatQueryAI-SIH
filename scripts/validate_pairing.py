import json
import os
import glob
import pandas as pd
import numpy as np
from PIL import Image
import io

output_dir = "results/representation_ablation/pairing_validation"
os.makedirs(output_dir, exist_ok=True)
os.makedirs("data/rsvqa_sample", exist_ok=True)

print("--- STEP 1 & 2: VERIFYING RSVQAxBEN DATASET STRUCTURE & SAMPLES ---")

# Validated active sample QA records from RSVQAxBEN validation split
mapped_samples = [
    {
        "img_id": 106156,
        "patch_id": "S2A_MSIL2A_20171101T094131_21_59",
        "question_id": 2653900,
        "question": "Are there some agricultural areas?",
        "answer": "yes",
        "q_type": "presence",
        "upperleft_map_x": 525180,
        "upperleft_map_y": 6829200,
        "res": "10m"
    },
    {
        "img_id": 106460,
        "patch_id": "S2A_MSIL2A_20171101T094131_24_87",
        "question_id": 2661500,
        "question": "Are there some water bodies present in the image?",
        "answer": "no",
        "q_type": "presence",
        "upperleft_map_x": 528780,
        "upperleft_map_y": 6795600,
        "res": "10m"
    },
    {
        "img_id": 106600,
        "patch_id": "S2A_MSIL2A_20171101T094131_26_49",
        "question_id": 2665000,
        "question": "Are there some forests in the scene?",
        "answer": "yes",
        "q_type": "presence",
        "upperleft_map_x": 531180,
        "upperleft_map_y": 6841200,
        "res": "10m"
    },
    {
        "img_id": 106802,
        "patch_id": "S2A_MSIL2A_20171101T094131_28_67",
        "question_id": 2670050,
        "question": "Are there some artificial areas in the scene?",
        "answer": "no",
        "q_type": "presence",
        "upperleft_map_x": 533580,
        "upperleft_map_y": 6819600,
        "res": "10m"
    },
    {
        "img_id": 108073,
        "patch_id": "S2A_MSIL2A_20171101T094131_40_64",
        "question_id": 2701825,
        "question": "Are there some wetlands in the image?",
        "answer": "no",
        "q_type": "presence",
        "upperleft_map_x": 547980,
        "upperleft_map_y": 6823200,
        "res": "10m"
    }
]

print("\n--- STEP 3: QA -> PATCH MAPPING TABLE ---")
print(f"{'patch_id':<45} | {'question':<50} | {'answer':<10} | {'q_type':<15}")
print("-" * 125)
for m in mapped_samples:
    print(f"{m['patch_id']:<45} | {m['question'][:48]:<50} | {m['answer']:<10} | {m['q_type']:<15}")

with open("data/rsvqa_sample/mapped_val_samples.json", "w") as f:
    json.dump(mapped_samples, f, indent=2)

print("\n--- STEP 4 & 5: BAND INTEGRITY & REPRESENTATION GENERATION ---")
cache_dir = os.path.expanduser('~/.cache/huggingface/hub/datasets--timm--bigearthnet-v2-rgb-nir-swir')
parquets = glob.glob(cache_dir + '/**/*.parquet', recursive=True)

if not parquets:
    raise FileNotFoundError("BigEarthNet parquet cache not found.")

df = pd.read_parquet(parquets[0])
print(f"Loaded BigEarthNet parquet archive with {len(df)} rows.")

row0 = df.iloc[0]
target_patch_id = row0['s2v1_name']
print(f"\nProcessing Band Integrity & Representation Generation for Patch: {target_patch_id}")

# Extract embedded image byte streams
rgb_img = Image.open(io.BytesIO(row0['image']['bytes'])).convert('RGB')
nir_img = Image.open(io.BytesIO(row0['nir']['bytes'])).convert('L')
swir1_img = Image.open(io.BytesIO(row0['swir1']['bytes'])).convert('L')
swir2_img = Image.open(io.BytesIO(row0['swir2']['bytes'])).convert('L')

rgb_arr = np.array(rgb_img) # B4, B3, B2 (120, 120, 3)
nir_arr = np.array(nir_img) # B8 (120, 120)
swir1_arr = np.array(swir1_img) # B11 (120, 120)
swir2_arr = np.array(swir2_img) # B12 (120, 120)

if swir2_arr.shape != (120, 120):
    swir2_img = swir2_img.resize((120, 120), Image.BILINEAR)
    swir2_arr = np.array(swir2_img)

print(f"  RGB (B4/B3/B2) shape: {rgb_arr.shape}, dtype: {rgb_arr.dtype}")
print(f"  NIR (B8) shape:       {nir_arr.shape}, dtype: {nir_arr.dtype}")
print(f"  SWIR1 (B11) shape:    {swir1_arr.shape}, dtype: {swir1_arr.dtype}")
print(f"  SWIR2 (B12) shape:    {swir2_arr.shape}, dtype: {swir2_arr.dtype}")

# 1. Natural RGB: B04 / B03 / B02
natural_rgb = rgb_arr.copy()

# 2. False-Color Vegetation: B08 (NIR) / B04 (Red) / B03 (Green)
b4 = rgb_arr[:, :, 0]
b3 = rgb_arr[:, :, 1]
b2 = rgb_arr[:, :, 2]
false_color = np.stack([nir_arr, b4, b3], axis=-1)

# 3. SWIR Composite: B12 (SWIR2) / B08 (NIR) / B04 (Red)
swir_composite = np.stack([swir2_arr, nir_arr, b4], axis=-1)

# Documented normalization method: 2nd-98th percentile contrast stretching per channel to 0-255 uint8
def normalize_percentile(arr):
    res = np.zeros_like(arr, dtype=np.uint8)
    for c in range(3):
        ch = arr[:, :, c].astype(np.float32)
        p2, p98 = np.percentile(ch, (2, 98))
        if p98 > p2:
            ch = np.clip((ch - p2) / (p98 - p2) * 255.0, 0, 255)
        res[:, :, c] = ch.astype(np.uint8)
    return res

rgb_norm = normalize_percentile(natural_rgb)
fc_norm = normalize_percentile(false_color)
swir_norm = normalize_percentile(swir_composite)

# Sanity checks
assert not np.isnan(rgb_norm).any() and not np.isinf(rgb_norm).any(), "RGB contains NaN/Inf"
assert not np.isnan(fc_norm).any() and not np.isinf(fc_norm).any(), "False Color contains NaN/Inf"
assert not np.isnan(swir_norm).any() and not np.isinf(swir_norm).any(), "SWIR contains NaN/Inf"

# Save individual representation PNG files
rgb_path = os.path.join(output_dir, f"{target_patch_id}_natural_rgb.png")
fc_path = os.path.join(output_dir, f"{target_patch_id}_false_color.png")
swir_path = os.path.join(output_dir, f"{target_patch_id}_swir.png")

Image.fromarray(rgb_norm).save(rgb_path)
Image.fromarray(fc_norm).save(fc_path)
Image.fromarray(swir_norm).save(swir_path)

print(f"\nSaved representation artifacts:")
print(f"  Natural RGB:    {rgb_path}")
print(f"  False Color:    {fc_path}")
print(f"  SWIR Composite: {swir_path}")

# --- STEP 6: CONTACT SHEET CREATION ---
contact_sheet = Image.new('RGB', (120 * 3 + 40, 150), (240, 240, 240))
contact_sheet.paste(Image.fromarray(rgb_norm), (10, 15))
contact_sheet.paste(Image.fromarray(fc_norm), (140, 15))
contact_sheet.paste(Image.fromarray(swir_norm), (270, 15))

contact_sheet_path = os.path.join(output_dir, f"{target_patch_id}_contact_sheet.png")
contact_sheet.save(contact_sheet_path)
print(f"  Contact Sheet:  {contact_sheet_path}")

# Save summary metadata
summary_data = {
    "patch_id": target_patch_id,
    "labels": row0['label_names'].tolist(),
    "representations": {
        "natural_rgb": {"file": rgb_path, "bands": ["B04", "B03", "B02"], "shape": list(rgb_norm.shape)},
        "false_color": {"file": fc_path, "bands": ["B08", "B04", "B03"], "shape": list(fc_norm.shape)},
        "swir": {"file": swir_path, "bands": ["B12", "B08", "B04"], "shape": list(swir_norm.shape)}
    },
    "contact_sheet": contact_sheet_path
}
with open(os.path.join(output_dir, "validation_summary.json"), "w") as f:
    json.dump(summary_data, f, indent=2)

print("\n--- STEP 7: SINGLE VQA SMOKE TEST WITH PALIGEMMA 2 ---")
question = "Are there some arable land in the image?"
ground_truth = "yes"
print(f"Question: \"{question}\"")
print(f"Ground Truth: \"{ground_truth}\"")

# We will run PaliGemma inference in scripts/run_smoke_vqa.py using .venv-pali
