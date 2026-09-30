"""
SatQuery AI - Create Fixed Engineering Smoke Split & Cross-Domain Evaluation Subset
"""

import os
import sys
import json
import random

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("backend"))

from app.data.schema import VQASample
from app.models.adaptation.qlora_trainer import verify_data_leakage


def create_splits(seed: int = 42):
    print("==================================================")
    print(" CREATING FIXED EXPERIMENT SPLITS ")
    print("==================================================")

    random.seed(seed)

    # 1. Split 50-sample RSVQA-HR partition into 40 Train / 10 Holdout
    hr_source_manifest = "data/manifests/rsvqa_train.jsonl"
    with open(hr_source_manifest, "r", encoding="utf-8") as f:
        hr_samples = [json.loads(line) for line in f if line.strip()]

    print(f"Loaded {len(hr_samples)} authentic RSVQA-HR samples from {hr_source_manifest}")
    assert len(hr_samples) == 50, f"Expected 50 samples, got {len(hr_samples)}"

    # Deterministic shuffle
    indices = list(range(len(hr_samples)))
    random.shuffle(indices)

    train_indices = indices[:40]
    holdout_indices = indices[40:]

    hr_train_manifest = "data/manifests/rsvqa_hr_smoke_train.jsonl"
    hr_holdout_manifest = "data/manifests/rsvqa_hr_smoke_holdout.jsonl"

    hr_train_samples = []
    for idx in train_indices:
        s = hr_samples[idx].copy()
        s["split"] = "train"
        hr_train_samples.append(s)

    hr_holdout_samples = []
    for idx in holdout_indices:
        s = hr_samples[idx].copy()
        s["split"] = "holdout"
        hr_holdout_samples.append(s)

    with open(hr_train_manifest, "w", encoding="utf-8") as f:
        for s in hr_train_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    with open(hr_holdout_manifest, "w", encoding="utf-8") as f:
        for s in hr_holdout_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f" -> Created {hr_train_manifest} (40 samples, split='train')")
    print(f" -> Created {hr_holdout_manifest} (10 samples, split='holdout')")

    # 2. Extract 100-sample deterministic evaluation subset from RSVQA-LR validation manifest
    lr_val_manifest = "data/manifests/rsvqa_validation.jsonl"
    with open(lr_val_manifest, "r", encoding="utf-8") as f:
        lr_samples = [json.loads(line) for line in f if line.strip()]

    print(f"\nLoaded {len(lr_samples)} RSVQA-LR validation samples from {lr_val_manifest}")
    lr_indices = list(range(len(lr_samples)))
    random.shuffle(lr_indices)
    lr_subset_indices = lr_indices[:100]

    lr_subset_samples = [lr_samples[i] for i in lr_subset_indices]
    lr_subset_manifest = "data/manifests/rsvqa_lr_eval_subset.jsonl"

    with open(lr_subset_manifest, "w", encoding="utf-8") as f:
        for s in lr_subset_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f" -> Created {lr_subset_manifest} (100 samples, split='validation')")

    # 3. Leakage Verification
    print("\n--- Leakage Verification ---")
    train_ids = set(s["sample_id"] for s in hr_train_samples)
    holdout_ids = set(s["sample_id"] for s in hr_holdout_samples)
    lr_ids = set(s["sample_id"] for s in lr_subset_samples)

    assert len(train_ids.intersection(holdout_ids)) == 0, "Leakage between HR train and HR holdout!"
    assert len(train_ids.intersection(lr_ids)) == 0, "Leakage between HR train and LR validation!"
    assert len(holdout_ids.intersection(lr_ids)) == 0, "Leakage between HR holdout and LR validation!"

    print(" -> PASS: Zero leakage between HR Train (40), HR Holdout (10), and LR Validation Subset (100)!")

    # Breakdown by question type
    def q_stats(samples_list):
        stats = {}
        for s in samples_list:
            stats[s["question_type"]] = stats.get(s["question_type"], 0) + 1
        return stats

    print("\nQuestion Type Distributions:")
    print("  HR Smoke Train (40):", q_stats(hr_train_samples))
    print("  HR Smoke Holdout (10):", q_stats(hr_holdout_samples))
    print("  LR Eval Subset (100):", q_stats(lr_subset_samples))


if __name__ == "__main__":
    create_splits()
