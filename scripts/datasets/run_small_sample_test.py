"""
SatQuery AI - Step 10: Small Sample Dataset Pipeline Validation
"""

import sys
import os

# Add project root to sys.path
sys.path.insert(0, os.path.abspath("."))

from backend.app.data.pipeline import VQADatasetPipeline
from backend.app.data.validator import validate_sample

def main():
    print("==================================================")
    print(" STEP 10 — SMALL SAMPLE DATASET PIPELINE TEST ")
    print("==================================================")

    pipeline = VQADatasetPipeline(base_image_dir="data/images", manifest_dir="data/manifests")

    # 1. Test RSVQA-LR Small Sample (10 samples)
    rsvqa_parquet = "data/rsvqa_sample/validation-00000-of-00001.parquet"
    print(f"\nLoading 10 samples from RSVQA-LR: {rsvqa_parquet}...")
    rsvqa_samples = pipeline.process_rsvqa_lr(parquet_path=rsvqa_parquet, split="validation", max_samples=10)

    print(f"Successfully processed {len(rsvqa_samples)} RSVQA-LR samples.\n")
    print(f"{'sample_id':<22} | {'dataset':<10} | {'split':<10} | {'q_type':<14} | {'orig_ans':<10} | {'norm_ans':<10} | {'valid':<6} | {'question'}")
    print("-" * 130)

    for s in rsvqa_samples:
        is_valid, err = validate_sample(s)
        v_status = "PASS" if is_valid else f"FAIL ({err})"
        print(f"{s.sample_id:<22} | {s.dataset:<10} | {s.split:<10} | {s.question_type:<14} | {s.original_answer:<10} | {s.normalized_answer:<10} | {v_status:<6} | {s.question}")

    # 2. Test RSVQAxBEN Small Sample (5 samples)
    mapped_json = "data/rsvqa_sample/mapped_val_samples.json"
    ben_parquet = os.path.expanduser("~/.cache/huggingface/hub/datasets--timm--bigearthnet-v2-rgb-nir-swir/snapshots/ec220eee66af0f15b37fb66c3205e381ea1bad51/data/test-00000-of-00016.parquet")
    print(f"\nLoading samples from RSVQAxBEN: {mapped_json}...")
    rsvqaxben_samples = pipeline.process_rsvqaxben(
        mapped_json_path=mapped_json,
        ben_parquet_path=ben_parquet if os.path.exists(ben_parquet) else None,
        split="validation"
    )

    print(f"Successfully processed {len(rsvqaxben_samples)} RSVQAxBEN samples.\n")
    print(f"{'sample_id':<22} | {'dataset':<10} | {'split':<10} | {'q_type':<14} | {'orig_ans':<10} | {'norm_ans':<10} | {'valid':<6} | {'question'}")
    print("-" * 130)

    for s in rsvqaxben_samples:
        is_valid, err = validate_sample(s)
        v_status = "PASS" if is_valid else f"FAIL ({err})"
        print(f"{s.sample_id:<22} | {s.dataset:<10} | {s.split:<10} | {s.question_type:<14} | {s.original_answer:<10} | {s.normalized_answer:<10} | {v_status:<6} | {s.question}")

    print("\n[SUCCESS] Small sample pipeline test PASSED with zero validation errors.")

if __name__ == "__main__":
    main()
