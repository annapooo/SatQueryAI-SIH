"""
BigEarthNet Remote Sensing Adaptation Data Preparation Pipeline.
Prepares reproducible, provenance-traceable BigEarthNet adaptation datasets
for PaliGemma 2 QLoRA domain adaptation while strictly isolating benchmark evaluation data.

SatQuery AI - Task 7.14
"""

import os
import io
import json
import glob
import hashlib
import random
import yaml
import numpy as np
import pandas as pd
from PIL import Image
from typing import Dict, List, Any, Tuple

# Mapping of raw class names to standardized, human-readable descriptions
CLASS_NAME_MAPPING = {
    "urban_fabric": "urban fabric",
    "industrial_commercial_units": "industrial or commercial units",
    "arable_land": "arable land",
    "permanent_crops": "permanent crops",
    "pastures": "pastures",
    "complex_cultivation_patterns": "complex cultivation patterns",
    "agriculture_with_natural_vegetation": "agriculture with natural vegetation",
    "agro_forestry_areas": "agro-forestry areas",
    "broad_leaved_forest": "broad-leaved forest",
    "coniferous_forest": "coniferous forest",
    "mixed_forest": "mixed forest",
    "natural_grassland_sparse_vegetation": "natural grassland or sparse vegetation",
    "moors_heathland_sclerophyllous_vegetation": "moors, heathland, or sclerophyllous vegetation",
    "transitional_woodland_shrub": "transitional woodland and shrub",
    "beaches_dunes_sands": "beaches, dunes, or sand plains",
    "inland_wetlands": "inland wetlands",
    "coastal_wetlands": "coastal wetlands",
    "inland_waters": "inland waters",
    "marine_waters": "marine waters"
}

BUILT_UP_CLASSES = {"urban_fabric", "industrial_commercial_units"}
WATER_CLASSES = {"inland_waters", "marine_waters", "inland_wetlands", "coastal_wetlands"}
FOREST_CLASSES = {"broad_leaved_forest", "coniferous_forest", "mixed_forest", "transitional_woodland_shrub"}
AGRICULTURE_CLASSES = {
    "arable_land", "permanent_crops", "pastures",
    "complex_cultivation_patterns", "agriculture_with_natural_vegetation", "agro_forestry_areas"
}

def generate_deterministic_caption(labels: List[str], country: str, tile: str, template_id: str = "ben_s2_caption_v1") -> Tuple[str, Dict[str, Any]]:
    """
    Generate deterministic, hallucination-free remote-sensing caption from authoritative labels.
    Preserves exact ground-truth semantics without fabricating unverified geographic details.
    """
    label_set = set(labels)
    # Sort labels deterministically
    sorted_labels = sorted(labels)
    human_labels = [CLASS_NAME_MAPPING.get(lbl, lbl.replace("_", " ")) for lbl in sorted_labels]
    
    built_up = "yes" if any(lbl in BUILT_UP_CLASSES for lbl in label_set) else "no"
    water = "yes" if any(lbl in WATER_CLASSES for lbl in label_set) else "no"
    forest = "yes" if any(lbl in FOREST_CLASSES for lbl in label_set) else "no"
    agriculture = "yes" if any(lbl in AGRICULTURE_CLASSES for lbl in label_set) else "no"
    
    labels_str = ", ".join(human_labels) if human_labels else "unclassified terrain"
    
    if template_id == "ben_s2_caption_v1":
        caption = (
            f"Sentinel-2 remote-sensing patch in {country} (Tile {tile}). "
            f"Land-cover categories present: {labels_str}. "
            f"Built-up presence: {built_up}. Water presence: {water}."
        )
    elif template_id == "ben_s2_concise_v1":
        caption = f"A Sentinel-2 satellite image displaying {labels_str} in {country}."
    else:
        raise ValueError(f"Unknown template_id: {template_id}")
        
    attr_metadata = {
        "template_id": template_id,
        "template_version": "1.0",
        "built_up_presence": built_up,
        "water_presence": water,
        "forest_presence": forest,
        "agriculture_presence": agriculture,
        "num_labels": len(labels)
    }
    return caption, attr_metadata


def check_evaluation_isolation(candidate_records: List[Dict[str, Any]], manifests_dir: str) -> Dict[str, Any]:
    """
    Verify complete benchmark isolation by checking that no candidate adaptation records
    leak into or overlap with official/benchmark RSVQA or VRSBench evaluation manifests.
    """
    manifest_files = glob.glob(os.path.join(manifests_dir, "*.jsonl"))
    isolation_results = {}
    
    candidate_patch_ids = {r["patch_id"] for r in candidate_records}
    candidate_sample_ids = {r["sample_id"] for r in candidate_records}
    
    for mf in manifest_files:
        fname = os.path.basename(mf)
        if "bigearthnet" in fname:
            continue
            
        with open(mf, "r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
            
        eval_patch_ids = set()
        eval_sample_ids = set()
        for item in lines:
            for k in ["patch_id", "image_id", "img_path", "image_path"]:
                if k in item and isinstance(item[k], str):
                    eval_patch_ids.add(item[k])
                    eval_patch_ids.add(os.path.basename(item[k]))
            if "sample_id" in item:
                eval_sample_ids.add(item["sample_id"])
                
        patch_overlap = candidate_patch_ids.intersection(eval_patch_ids)
        sample_overlap = candidate_sample_ids.intersection(eval_sample_ids)
        
        isolation_results[fname] = {
            "total_benchmark_records": len(lines),
            "patch_overlap_count": len(patch_overlap),
            "sample_overlap_count": len(sample_overlap),
            "leakage_detected": len(patch_overlap) > 0 or len(sample_overlap) > 0
        }
        
    return isolation_results


def prepare_adaptation_dataset(
    parquet_path: str = None,
    output_image_dir: str = "data/images/bigearthnet",
    output_manifest_dir: str = "data/manifests",
    config_path: str = "configs/bigearthnet_preprocessing.yaml",
    train_ratio: float = 0.9,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Main preparation pipeline: extracts images, validates bands, computes provenance metadata,
    generates deterministic captions, performs duplicate/leakage checks, and writes train/validation manifests.
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # 1. Locate parquet archive
    if parquet_path is None:
        hf_cache = os.path.expanduser("~/.cache/huggingface/hub/datasets--timm--bigearthnet-v2-rgb-nir-swir")
        parquets = glob.glob(hf_cache + "/**/*.parquet", recursive=True)
        if not parquets:
            raise FileNotFoundError(f"No BigEarthNet parquet files found in cache at {hf_cache}")
        parquet_path = parquets[0]
        
    print(f"[1/7] Loading BigEarthNet archive from: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    total_raw_rows = len(df)
    print(f"      Loaded {total_raw_rows} raw patches.")
    
    # 2. Load Preprocessing Config
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config_version = config.get("config_version", "1.0.0")
    
    # 3. Create destination image directory
    os.makedirs(output_image_dir, exist_ok=True)
    os.makedirs(output_manifest_dir, exist_ok=True)
    
    # 4. Process all rows and build adaptation records
    print(f"[2/7] Validating patches, extracting images, and generating deterministic captions...")
    records = []
    invalid_patches = 0
    all_label_counts = {}
    
    for idx in range(len(df)):
        row = df.iloc[idx]
        image_id = str(row["image_id"])
        country = str(row["country"])
        tile = str(row["tile"])
        raw_labels = list(row["label_names"])
        
        # Track label frequencies
        for lbl in raw_labels:
            all_label_counts[lbl] = all_label_counts.get(lbl, 0) + 1
            
        # Extract RGB image
        rgb_raw = row["image"]["bytes"]
        rgb_img = Image.open(io.BytesIO(rgb_raw))
        
        if rgb_img.size != (120, 120) or rgb_img.mode != "RGB":
            invalid_patches += 1
            continue
            
        # Save image file
        img_rel_path = f"data/images/bigearthnet/{image_id}.png"
        img_abs_path = os.path.abspath(img_rel_path)
        if not os.path.exists(img_abs_path):
            rgb_img.save(img_abs_path, format="PNG")
            
        # Generate deterministic caption
        caption, attr_meta = generate_deterministic_caption(
            labels=raw_labels,
            country=country,
            tile=tile,
            template_id="ben_s2_caption_v1"
        )
        
        # Build immutable provenance record
        sample_id = f"ben_adapt_{image_id.lower()}"
        
        record = {
            "dataset": "BigEarthNet-S2-v2.0",
            "dataset_version": "2.0",
            "split": "adaptation_train", # assigned during split partitioning
            "sample_id": sample_id,
            "patch_id": image_id,
            "image_path": img_rel_path.replace("\\", "/"),
            "labels": raw_labels,
            "caption": caption,
            "metadata": {
                "source_archive": "timm/bigearthnet-v2-rgb-nir-swir",
                "source_version": "2.0",
                "sensor": "Sentinel-2 MSI Level-2A",
                "acquisition_date": str(row["acquisition_time"]),
                "tile_id": tile,
                "country": country,
                "epsg": int(row["epsg"]),
                "utm_coords": [float(row["utm_x"]), float(row["utm_y"])],
                "lat_lon": [float(row["lat"]), float(row["lon"])],
                "satellite": str(row["satellite"]),
                "relative_orbit": int(row["relative_orbit"]),
                "patch_row": int(row["patch_row"]),
                "patch_col": int(row["patch_col"]),
                "s1_name": str(row["s1_name"]),
                "s2v1_name": str(row["s2v1_name"]),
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
                "template_attributes": attr_meta,
                "preprocessing_config_version": config_version
            },
            "preprocessing_config_version": config_version
        }
        records.append(record)
        
    print(f"      Processed {len(records)} valid records ({invalid_patches} invalid).")
    
    # 5. Deduplication & Internal Integrity
    print(f"[3/7] Performing internal deduplication check...")
    patch_ids = [r["patch_id"] for r in records]
    sample_ids = [r["sample_id"] for r in records]
    
    unique_patch_ids = set(patch_ids)
    unique_sample_ids = set(sample_ids)
    
    duplicate_patch_count = len(patch_ids) - len(unique_patch_ids)
    duplicate_sample_count = len(sample_ids) - len(unique_sample_ids)
    
    print(f"      Unique patches: {len(unique_patch_ids)}, Duplicates: {duplicate_patch_count}")
    print(f"      Unique sample IDs: {len(unique_sample_ids)}, Duplicates: {duplicate_sample_count}")
    
    if duplicate_patch_count > 0 or duplicate_sample_count > 0:
        raise ValueError(f"Integrity check failed: duplicate patches or samples found!")
        
    # 6. Benchmark Isolation Verification
    print(f"[4/7] Checking benchmark isolation against RSVQA / VRSBench manifests...")
    isolation_results = check_evaluation_isolation(records, output_manifest_dir)
    for k, v in isolation_results.items():
        print(f"      Manifest '{k}': {v['total_benchmark_records']} records, Overlap: {v['patch_overlap_count']} (Leakage: {v['leakage_detected']})")
        if v["leakage_detected"]:
            raise ValueError(f"CRITICAL LEAKAGE DETECTED in manifest {k}!")
            
    # 7. Deterministic Split Partitioning
    print(f"[5/7] Creating deterministic split (train_ratio={train_ratio}, seed={seed})...")
    # Shuffle deterministically
    indices = list(range(len(records)))
    random.shuffle(indices)
    
    split_point = int(len(records) * train_ratio)
    train_indices = set(indices[:split_point])
    val_indices = set(indices[split_point:])
    
    train_records = []
    val_records = []
    
    for idx, rec in enumerate(records):
        rec_copy = dict(rec)
        if idx in train_indices:
            rec_copy["split"] = "adaptation_train"
            train_records.append(rec_copy)
        else:
            rec_copy["split"] = "adaptation_validation"
            val_records.append(rec_copy)
            
    print(f"      Adaptation Train: {len(train_records)} samples")
    print(f"      Adaptation Validation: {len(val_records)} samples")
    
    # 8. Write Manifest Files
    train_manifest_path = os.path.join(output_manifest_dir, "bigearthnet_adaptation_train.jsonl")
    val_manifest_path = os.path.join(output_manifest_dir, "bigearthnet_adaptation_validation.jsonl")
    
    print(f"[6/7] Writing manifest files...")
    with open(train_manifest_path, "w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"      Saved: {train_manifest_path} ({os.path.getsize(train_manifest_path)} bytes)")
    
    with open(val_manifest_path, "w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"      Saved: {val_manifest_path} ({os.path.getsize(val_manifest_path)} bytes)")
    
    # 9. Compute Comprehensive Statistics
    print(f"[7/7] Computing dataset statistics...")
    unique_captions = len(set(r["caption"] for r in records))
    avg_labels_per_patch = sum(len(r["labels"]) for r in records) / len(records)
    
    stats = {
        "total_patches": len(records),
        "valid_patches": len(records),
        "invalid_patches": invalid_patches,
        "num_unique_labels": len(all_label_counts),
        "label_frequencies": all_label_counts,
        "average_labels_per_patch": round(avg_labels_per_patch, 2),
        "unique_captions_count": unique_captions,
        "train_samples_count": len(train_records),
        "val_samples_count": len(val_records),
        "duplicate_count": duplicate_patch_count,
        "benchmark_isolation": isolation_results,
        "train_manifest": train_manifest_path,
        "val_manifest": val_manifest_path
    }
    
    return stats


if __name__ == "__main__":
    stats = prepare_adaptation_dataset()
    print("\n" + "="*50)
    print("BIGEARTHNET ADAPTATION PREPARATION COMPLETE")
    print("="*50)
    print(f"Total Adaptation Samples: {stats['total_patches']}")
    print(f"Adaptation Train Split:   {stats['train_samples_count']}")
    print(f"Adaptation Val Split:     {stats['val_samples_count']}")
    print(f"Unique Land-Cover Classes:{stats['num_unique_labels']}")
    print(f"Average Labels / Patch:   {stats['average_labels_per_patch']}")
    print(f"Unique Captions Generated:{stats['unique_captions_count']}")
    print(f"Duplicates:               {stats['duplicate_count']}")
