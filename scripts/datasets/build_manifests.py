"""
SatQuery AI - Full VQA Dataset Manifest Generation & Statistics Script
"""

import os
import sys
import json
from typing import Dict, Any

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath("."))

from backend.app.data.pipeline import VQADatasetPipeline
from backend.app.data.formatter import format_paligemma_example
from backend.app.data.validator import validate_sample


def main():
    print("==================================================")
    print(" SATQUERY AI — VQA DATASET MANIFEST BUILDER ")
    print("==================================================")

    pipeline = VQADatasetPipeline(
        base_image_dir="data/images",
        manifest_dir="data/manifests"
    )

    # ----------------------------------------------------
    # 1. RSVQA-LR Full Validation Split Preparation
    # ----------------------------------------------------
    rsvqa_parquet = "data/rsvqa_sample/validation-00000-of-00001.parquet"
    print(f"\n[1/3] Processing RSVQA-LR validation split from: {rsvqa_parquet}...")
    rsvqa_samples = pipeline.process_rsvqa_lr(
        parquet_path=rsvqa_parquet,
        split="validation"
    )
    print(f" -> Processed {len(rsvqa_samples)} RSVQA-LR samples.")

    # Export manifest
    rsvqa_manifest_path, rsvqa_summary = pipeline.export_manifest(
        rsvqa_samples,
        "rsvqa_validation.jsonl"
    )
    print(f" -> Manifest saved to: {rsvqa_manifest_path}")

    # Compute stats
    rsvqa_stats = pipeline.compute_statistics(rsvqa_samples)
    print(f" -> RSVQA-LR Statistics: {json.dumps(rsvqa_stats, indent=2)}")

    # ----------------------------------------------------
    # 2. RSVQAxBEN Validation Split Preparation
    # ----------------------------------------------------
    mapped_json = "data/rsvqa_sample/mapped_val_samples.json"
    ben_parquet = os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--timm--bigearthnet-v2-rgb-nir-swir/snapshots/ec220eee66af0f15b37fb66c3205e381ea1bad51/data/test-00000-of-00016.parquet"
    )
    print(f"\n[2/3] Processing RSVQAxBEN validation split from: {mapped_json}...")
    rsvqaxben_samples = pipeline.process_rsvqaxben(
        mapped_json_path=mapped_json,
        ben_parquet_path=ben_parquet if os.path.exists(ben_parquet) else None,
        split="validation"
    )
    print(f" -> Processed {len(rsvqaxben_samples)} RSVQAxBEN samples.")

    # Export manifest
    rsvqaxben_manifest_path, rsvqaxben_summary = pipeline.export_manifest(
        rsvqaxben_samples,
        "rsvqaxben_validation.jsonl"
    )
    print(f" -> Manifest saved to: {rsvqaxben_manifest_path}")

    # Compute stats
    rsvqaxben_stats = pipeline.compute_statistics(rsvqaxben_samples)
    print(f" -> RSVQAxBEN Statistics: {json.dumps(rsvqaxben_stats, indent=2)}")

    # ----------------------------------------------------
    # 3. Formatter & Tokenizer Compatibility Check
    # ----------------------------------------------------
    print("\n[3/3] Verifying PaliGemma 2 Formatter Compatibility...")
    sample_to_format = rsvqa_samples[0]
    pali_example = format_paligemma_example(sample_to_format)
    print(f"Sample PaliGemma Formatted Record:\n{json.dumps(pali_example, indent=2)}")

    print("\n==================================================")
    print(" MANIFEST BUILD COMPLETE ")
    print("==================================================")
    print(f"RSVQA-LR Manifest:    {rsvqa_manifest_path} ({len(rsvqa_samples)} samples)")
    print(f"RSVQAxBEN Manifest:   {rsvqaxben_manifest_path} ({len(rsvqaxben_samples)} samples)")


if __name__ == "__main__":
    main()
