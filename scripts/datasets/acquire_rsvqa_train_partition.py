"""
SatQuery AI - Authentic RSVQA Training Partition Acquisition & Manifest Builder
"""

import os
import sys
import io
import json
import hashlib
from typing import List, Dict, Any
from PIL import Image
import datasets

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("backend"))

from app.data.schema import VQASample, VQAMetadata
from app.data.normalization import normalize_question, normalize_answer
from app.data.classifier import classify_question_type, QUESTION_TYPE_SOURCE
from app.data.validator import validate_sample
from app.models.adaptation.qlora_trainer import verify_data_leakage


def acquire_training_partition(num_samples: int = 50, output_manifest: str = "data/manifests/rsvqa_train.jsonl"):
    print("==================================================")
    print(" ACQUIRING AUTHENTIC RSVQA TRAINING PARTITION ")
    print("==================================================")

    img_dir = "data/images/rsvqa_train"
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs("data/manifests", exist_ok=True)

    print(f"Streaming {num_samples} samples from authentic RSVQA train split...")
    ds = datasets.load_dataset("cpratikaki/RSVQA-HR_qwen_finetuning", split="train", streaming=True)

    samples: List[VQASample] = []
    image_hash_to_path: Dict[str, str] = {}
    image_hash_to_patch_id: Dict[str, str] = {}
    patch_counter = 0

    for idx, raw_sample in enumerate(ds.take(num_samples)):
        pil_img: Image.Image = raw_sample["image"]
        raw_q = str(raw_sample["question"])
        raw_a = str(raw_sample["answer"])

        # Compute image hash
        img_byte_arr = io.BytesIO()
        pil_img.save(img_byte_arr, format="PNG")
        img_bytes = img_byte_arr.getvalue()
        img_hash = hashlib.sha256(img_bytes).hexdigest()[:16]

        if img_hash not in image_hash_to_path:
            patch_id = f"rsvqa_hr_patch_{patch_counter:04d}_{img_hash}"
            img_filename = f"{patch_id}.png"
            img_filepath = os.path.join(img_dir, img_filename)

            with open(img_filepath, "wb") as f_out:
                f_out.write(img_bytes)

            image_hash_to_path[img_hash] = img_filepath
            image_hash_to_patch_id[img_hash] = patch_id
            patch_counter += 1

        saved_path = image_hash_to_path[img_hash]
        patch_id = image_hash_to_patch_id[img_hash]

        norm_q = normalize_question(raw_q)
        norm_a = normalize_answer(raw_a)
        q_type = classify_question_type(norm_q)

        sample_id = f"rsvqa_hr_train_{idx:06d}"

        meta = VQAMetadata(
            sensor="Aerial Orthophoto (USGS / RSVQA-HR)",
            spatial_resolution="0.15m",
            dimensions=[pil_img.size[0], pil_img.size[1]],
            channels=3,
            dtype="uint8",
            crs="EPSG:3857",
            extra={"image_hash": img_hash, "original_index": idx}
        )

        sample = VQASample(
            dataset="rsvqa_hr",
            split="train",
            sample_id=sample_id,
            patch_id=patch_id,
            image_path=saved_path.replace("\\", "/"),
            question=norm_q,
            original_question=raw_q,
            original_answer=raw_a,
            normalized_answer=norm_a,
            question_type=q_type,
            question_type_source=QUESTION_TYPE_SOURCE,
            metadata=meta
        )

        # Validate sample
        is_valid, err = validate_sample(sample)
        if not is_valid:
            raise ValueError(f"Sample validation failed for {sample_id}: {err}")

        samples.append(sample)

    # Export training manifest
    print(f"\nWriting {len(samples)} validated samples to {output_manifest}...")
    with open(output_manifest, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")

    print(f" -> Training manifest created: {output_manifest}")

    # Verify Leakage against Validation Manifest
    val_manifest = "data/manifests/rsvqa_validation.jsonl"
    print(f"\nChecking data leakage against validation manifest: {val_manifest}...")
    is_clean, err = verify_data_leakage(output_manifest, val_manifest)
    if not is_clean:
        raise ValueError(f"CRITICAL: Data leakage detected! {err}")
    print(" -> PASS: Zero data leakage between training and validation splits!")

    # Question Type Distribution
    q_types: Dict[str, int] = {}
    for s in samples:
        q_types[s.question_type] = q_types.get(s.question_type, 0) + 1
    print(f"\nTraining Partition Statistics (Total {len(samples)} samples):")
    print(f"  Unique Patches: {patch_counter}")
    print(f"  Question Types: {q_types}")

    return samples


if __name__ == "__main__":
    acquire_training_partition(num_samples=50)
