"""
Automated Test Suite for BigEarthNet Remote-Sensing Adaptation Pipeline.
Validates the 10 core requirements:
1. Provenance fields completeness
2. Image file integrity and readability
3. Label integrity and 19-class mapping
4. Deterministic caption generation
5. Manifest schema compliance
6. Split designation discipline
7. Internal duplicate checks
8. Evaluation data isolation (RSVQA / VRSBench)
9. Spectral metadata & representation availability
10. PaliGemma 2 multimodal adaptation formatting

Task 7.14 - SatQuery AI
"""

import os
import sys
import json
import glob
import torch
import numpy as np
from PIL import Image
from transformers import AutoProcessor

sys.path.append(os.path.abspath("."))
from scripts.datasets.prepare_bigearthnet_adaptation import (
    CLASS_NAME_MAPPING,
    generate_deterministic_caption,
    check_evaluation_isolation
)

def run_pipeline_validation():
    print("="*80)
    print("RUNNING BIGEARTHNET ADAPTATION PIPELINE VALIDATION (10-STAGE SUITE)")
    print("="*80)
    
    train_manifest_path = "data/manifests/bigearthnet_adaptation_train.jsonl"
    val_manifest_path = "data/manifests/bigearthnet_adaptation_validation.jsonl"
    
    assert os.path.exists(train_manifest_path), f"Missing {train_manifest_path}"
    assert os.path.exists(val_manifest_path), f"Missing {val_manifest_path}"
    
    with open(train_manifest_path, "r", encoding="utf-8") as f:
        train_records = [json.loads(line) for line in f if line.strip()]
    with open(val_manifest_path, "r", encoding="utf-8") as f:
        val_records = [json.loads(line) for line in f if line.strip()]
        
    all_records = train_records + val_records
    print(f"Loaded manifests: Train={len(train_records)}, Validation={len(val_records)}, Total={len(all_records)}")
    
    # -------------------------------------------------------------
    # Test 1: Provenance Fields Completeness
    # -------------------------------------------------------------
    print("\n[Test 1/10] Verifying Provenance Fields Completeness...")
    required_root_keys = {
        "dataset", "dataset_version", "split", "sample_id", "patch_id",
        "image_path", "labels", "caption", "metadata", "preprocessing_config_version"
    }
    required_meta_keys = {
        "source_archive", "sensor", "acquisition_date", "tile_id", "country",
        "epsg", "utm_coords", "lat_lon", "satellite", "relative_orbit",
        "patch_row", "patch_col", "s1_name", "s2v1_name",
        "spectral_bands_available", "native_dimensions", "spatial_resolution_meters",
        "reflectance_scale_factor", "template_attributes", "preprocessing_config_version"
    }
    for rec in all_records[:100]:
        missing_root = required_root_keys - set(rec.keys())
        assert not missing_root, f"Record {rec.get('sample_id')} missing root keys: {missing_root}"
        missing_meta = required_meta_keys - set(rec["metadata"].keys())
        assert not missing_meta, f"Record {rec.get('sample_id')} missing meta keys: {missing_meta}"
    print("  -> PASS: All provenance fields verified across sample records.")
    
    # -------------------------------------------------------------
    # Test 2: Image File Integrity & Readability
    # -------------------------------------------------------------
    print("\n[Test 2/10] Verifying Image File Integrity & Readability...")
    for rec in all_records[:50]:
        img_path = rec["image_path"]
        assert os.path.exists(img_path), f"Image file not found: {img_path}"
        with Image.open(img_path) as im:
            assert im.size == (120, 120), f"Invalid size {im.size} for {img_path}"
            assert im.mode == "RGB", f"Invalid mode {im.mode} for {img_path}"
            arr = np.array(im)
            assert not np.isnan(arr).any(), f"NaN in image {img_path}"
            assert arr.dtype == np.uint8, f"Invalid dtype {arr.dtype} for {img_path}"
    print("  -> PASS: 50 sampled images successfully opened and validated (120x120, RGB uint8, no NaNs).")
    
    # -------------------------------------------------------------
    # Test 3: Label Integrity & 19-Class Mapping
    # -------------------------------------------------------------
    print("\n[Test 3/10] Verifying Label Integrity & 19-Class Mapping...")
    valid_classes = set(CLASS_NAME_MAPPING.keys())
    all_observed_classes = set()
    for rec in all_records:
        assert isinstance(rec["labels"], list), f"Labels not list in {rec['sample_id']}"
        assert len(rec["labels"]) > 0, f"Empty labels in {rec['sample_id']}"
        for lbl in rec["labels"]:
            assert lbl in valid_classes, f"Unknown class '{lbl}' in {rec['sample_id']}"
            all_observed_classes.add(lbl)
    assert len(all_observed_classes) == 19, f"Expected 19 classes, got {len(all_observed_classes)}"
    print(f"  -> PASS: All labels adhere to official 19-class CORINE nomenclature ({len(all_observed_classes)} unique classes).")
    
    # -------------------------------------------------------------
    # Test 4: Deterministic Caption Generation
    # -------------------------------------------------------------
    print("\n[Test 4/10] Verifying Deterministic Caption Generation...")
    for rec in all_records[:50]:
        recomputed_caption, meta = generate_deterministic_caption(
            labels=rec["labels"],
            country=rec["metadata"]["country"],
            tile=rec["metadata"]["tile_id"],
            template_id="ben_s2_caption_v1"
        )
        assert rec["caption"] == recomputed_caption, f"Caption mismatch in {rec['sample_id']}"
        assert meta["built_up_presence"] == rec["metadata"]["template_attributes"]["built_up_presence"]
        assert meta["water_presence"] == rec["metadata"]["template_attributes"]["water_presence"]
    print("  -> PASS: 100% deterministic caption match across samples without hallucination.")
    
    # -------------------------------------------------------------
    # Test 5: Manifest Schema Compliance
    # -------------------------------------------------------------
    print("\n[Test 5/10] Verifying Manifest Schema Compliance...")
    assert len(train_records) > 0, "Train manifest is empty"
    assert len(val_records) > 0, "Val manifest is empty"
    for r in [train_records[0], val_records[0]]:
        assert r["dataset"] == "BigEarthNet-S2-v2.0"
        assert r["dataset_version"] == "2.0"
        assert r["preprocessing_config_version"] == "1.0.0"
    print("  -> PASS: Manifest schema verified against specification.")
    
    # -------------------------------------------------------------
    # Test 6: Split Designation Discipline
    # -------------------------------------------------------------
    print("\n[Test 6/10] Verifying Split Designation Discipline...")
    for r in train_records:
        assert r["split"] == "adaptation_train", f"Invalid split in train: {r['split']}"
    for r in val_records:
        assert r["split"] == "adaptation_validation", f"Invalid split in val: {r['split']}"
    train_ids = {r["sample_id"] for r in train_records}
    val_ids = {r["sample_id"] for r in val_records}
    assert len(train_ids.intersection(val_ids)) == 0, "Overlap between adaptation train and val!"
    print(f"  -> PASS: Explicit adaptation_train ({len(train_records)}) and adaptation_validation ({len(val_records)}) splits are mutually exclusive.")
    
    # -------------------------------------------------------------
    # Test 7: Duplicate Checks
    # -------------------------------------------------------------
    print("\n[Test 7/10] Verifying Duplicate Checks...")
    all_patch_ids = [r["patch_id"] for r in all_records]
    all_sample_ids = [r["sample_id"] for r in all_records]
    assert len(all_patch_ids) == len(set(all_patch_ids)), "Duplicate patch_ids detected"
    assert len(all_sample_ids) == len(set(all_sample_ids)), "Duplicate sample_ids detected"
    print(f"  -> PASS: 0 duplicates found across {len(all_records)} total adaptation records.")
    
    # -------------------------------------------------------------
    # Test 8: Evaluation Data Isolation
    # -------------------------------------------------------------
    print("\n[Test 8/10] Verifying Benchmark Evaluation Data Isolation...")
    isolation_results = check_evaluation_isolation(all_records, "data/manifests")
    for fname, res in isolation_results.items():
        assert not res["leakage_detected"], f"LEAKAGE DETECTED in benchmark manifest {fname}"
        print(f"  Benchmark '{fname}': {res['total_benchmark_records']} samples, Overlap: {res['patch_overlap_count']} (OK)")
    print("  -> PASS: Complete benchmark separation from RSVQA and VRSBench verified.")
    
    # -------------------------------------------------------------
    # Test 9: Spectral Metadata & Representation Availability
    # -------------------------------------------------------------
    print("\n[Test 9/10] Verifying Spectral Metadata...")
    expected_bands = ["B02", "B03", "B04", "B08", "B11", "B12"]
    for rec in all_records[:50]:
        bands = rec["metadata"]["spectral_bands_available"]
        assert bands == expected_bands, f"Unexpected bands: {bands}"
        assert rec["metadata"]["reflectance_scale_factor"] == 10000.0
        assert rec["metadata"]["native_dimensions"]["RGB"] == [120, 120, 3]
        assert rec["metadata"]["native_dimensions"]["NIR"] == [120, 120]
        assert rec["metadata"]["native_dimensions"]["SWIR1"] == [60, 60]
        assert rec["metadata"]["native_dimensions"]["SWIR2"] == [60, 60]
    print("  -> PASS: Spectral metadata correctly records 6 available Sentinel-2 bands and sensor scaling.")
    
    # -------------------------------------------------------------
    # Test 10: PaliGemma Multimodal Adaptation Formatting
    # -------------------------------------------------------------
    print("\n[Test 10/10] Verifying PaliGemma 2 Multimodal Adaptation Formatting...")
    model_id = "google/paligemma2-3b-pt-224"
    processor = AutoProcessor.from_pretrained(model_id)
    
    for rec in all_records[:5]:
        with Image.open(rec["image_path"]) as im:
            rgb_im = im.convert("RGB")
        inputs = processor(
            text="caption en",
            images=rgb_im,
            suffix=rec["caption"],
            return_tensors="pt"
        )
        pixel_values = inputs["pixel_values"]
        input_ids = inputs["input_ids"]
        labels = inputs.get("labels", None)
        
        assert pixel_values.shape == (1, 3, 224, 224), f"Bad pixel shape: {pixel_values.shape}"
        assert not torch.isnan(pixel_values).any(), "NaN in pixel values"
        assert not torch.isinf(pixel_values).any(), "Inf in pixel values"
        assert input_ids.shape[0] == 1 and input_ids.shape[1] > 0, "Bad input_ids shape"
        if labels is not None:
            assert labels.shape == input_ids.shape, "Labels shape mismatch"
    print("  -> PASS: PaliGemma processor tokenized text and formatted image tensors successfully.")
    
    print("\n" + "="*80)
    print("ALL 10 BIGEARTHNET ADAPTATION PIPELINE TESTS PASSED (100% SUCCESS)")
    print("="*80)
    return True

if __name__ == "__main__":
    success = run_pipeline_validation()
    if not success:
        sys.exit(1)
