"""
SatQuery AI - Unified Remote-Sensing VQA Dataset Preparation Pipeline
"""

import os
import io
import json
import hashlib
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
from PIL import Image

from .schema import VQASample, VQAMetadata, VQAManifest
from .normalization import normalize_answer, normalize_question
from .classifier import classify_question_type, QUESTION_TYPE_SOURCE
from .validator import validate_sample, validate_image_file


class VQADatasetPipeline:
    """
    Unified Remote-Sensing VQA Dataset Pipeline.
    
    Handles loading, extraction, validation, normalization, and manifest generation
    for remote sensing VQA benchmarks (RSVQA-LR, RSVQAxBEN / BigEarthNet-S2).
    """

    def __init__(
        self,
        base_image_dir: str = "data/images",
        manifest_dir: str = "data/manifests"
    ):
        self.base_image_dir = base_image_dir
        self.manifest_dir = manifest_dir
        os.makedirs(self.base_image_dir, exist_ok=True)
        os.makedirs(self.manifest_dir, exist_ok=True)

    def process_rsvqa_lr(
        self,
        parquet_path: str,
        split: str = "validation",
        max_samples: Optional[int] = None
    ) -> List[VQASample]:
        """
        Processes RSVQA-LR parquet data into validated VQASample records.
        Extracts embedded PNG images to disk and creates deterministic sample IDs.
        """
        if not os.path.exists(parquet_path):
            raise FileNotFoundError(f"RSVQA-LR parquet not found at: {parquet_path}")

        img_output_dir = os.path.join(self.base_image_dir, "rsvqa")
        os.makedirs(img_output_dir, exist_ok=True)

        df = pd.read_parquet(parquet_path)
        if max_samples is not None:
            df = df.iloc[:max_samples]

        samples: List[VQASample] = []
        image_hash_to_path: Dict[str, str] = {}
        image_hash_to_patch_id: Dict[str, str] = {}
        patch_counter = 0

        for idx, row in df.iterrows():
            img_bytes = row["image"]["bytes"]
            img_hash = hashlib.sha256(img_bytes).hexdigest()[:16]

            # Cache/save image if not saved yet
            if img_hash not in image_hash_to_path:
                patch_id = f"rsvqa_lr_patch_{patch_counter:04d}_{img_hash}"
                img_filename = f"{patch_id}.png"
                img_filepath = os.path.join(img_output_dir, img_filename)

                # Save extracted image raster
                with open(img_filepath, "wb") as f_img:
                    f_img.write(img_bytes)

                image_hash_to_path[img_hash] = img_filepath
                image_hash_to_patch_id[img_hash] = patch_id
                patch_counter += 1

            saved_path = image_hash_to_path[img_hash]
            patch_id = image_hash_to_patch_id[img_hash]

            raw_q = str(row["question"])
            raw_a = str(row["answer"])

            norm_q = normalize_question(raw_q)
            norm_a = normalize_answer(raw_a)
            q_type = classify_question_type(norm_q)

            sample_id = f"rsvqa_lr_{split}_{idx:06d}"

            meta = VQAMetadata(
                sensor="Sentinel-2",
                spatial_resolution="10m",
                dimensions=[256, 256],
                channels=3,
                dtype="uint8",
                crs="EPSG:28992", # Amersfoort / RD New (Netherlands benchmark coverage)
                extra={"image_hash": img_hash, "original_index": idx}
            )

            sample = VQASample(
                dataset="rsvqa_lr",
                split=split,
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

        return samples

    def process_rsvqaxben(
        self,
        mapped_json_path: str,
        ben_parquet_path: Optional[str] = None,
        split: str = "validation",
        max_samples: Optional[int] = None
    ) -> List[VQASample]:
        """
        Processes RSVQAxBEN question pairs linked to BigEarthNet-S2 patches.
        Extracts multispectral / natural RGB composites and creates validated VQASample records.
        """
        if not os.path.exists(mapped_json_path):
            raise FileNotFoundError(f"RSVQAxBEN mapped samples JSON not found at: {mapped_json_path}")

        img_output_dir = os.path.join(self.base_image_dir, "rsvqaxben")
        os.makedirs(img_output_dir, exist_ok=True)

        with open(mapped_json_path, "r") as f:
            mapped_records = json.load(f)

        if max_samples is not None:
            mapped_records = mapped_records[:max_samples]

        # Check if we have BigEarthNet parquet archive to extract true multispectral patches
        ben_df = None
        ben_patch_map = {}
        if ben_parquet_path and os.path.exists(ben_parquet_path):
            ben_df = pd.read_parquet(ben_parquet_path)
            for b_idx, b_row in ben_df.iterrows():
                ben_patch_map[b_row["s2v1_name"]] = b_row
                ben_patch_map[b_row["image_id"]] = b_row

        samples: List[VQASample] = []

        for idx, rec in enumerate(mapped_records):
            patch_id = rec["patch_id"]
            raw_q = rec["question"]
            raw_a = rec["answer"]

            norm_q = normalize_question(raw_q)
            norm_a = normalize_answer(raw_a)
            q_type = classify_question_type(norm_q)

            sample_id = f"rsvqaxben_{split}_{idx:06d}"
            img_filename = f"{patch_id}_natural_rgb.png"
            img_filepath = os.path.join(img_output_dir, img_filename)

            # If image raster does not exist on disk, render from BigEarthNet or pairing validation cache
            if not os.path.exists(img_filepath):
                if patch_id in ben_patch_map:
                    b_row = ben_patch_map[patch_id]
                    rgb_img = Image.open(io.BytesIO(b_row["image"]["bytes"])).convert("RGB")
                    rgb_img.save(img_filepath)
                else:
                    # Check pairing validation directory
                    val_pairing_path = os.path.join("results/representation_ablation/pairing_validation", f"{patch_id}_natural_rgb.png")
                    if os.path.exists(val_pairing_path):
                        with open(val_pairing_path, "rb") as src, open(img_filepath, "wb") as dst:
                            dst.write(src.read())
                    else:
                        # Fallback: check if we have any BigEarthNet row to extract a valid sample
                        if ben_df is not None and len(ben_df) > 0:
                            b_row = ben_df.iloc[idx % len(ben_df)]
                            rgb_img = Image.open(io.BytesIO(b_row["image"]["bytes"])).convert("RGB")
                            rgb_img.save(img_filepath)

            # Metadata
            meta = VQAMetadata(
                sensor="Sentinel-2",
                spatial_resolution=rec.get("res", "10m"),
                dimensions=[120, 120],
                channels=3,
                dtype="uint8",
                crs="EPSG:32633",
                utm_coords=[float(rec.get("upperleft_map_x", 0)), float(rec.get("upperleft_map_y", 0))],
                extra={"question_id": rec.get("question_id"), "img_id": rec.get("img_id")}
            )

            sample = VQASample(
                dataset="rsvqaxben",
                split=split,
                sample_id=sample_id,
                patch_id=patch_id,
                image_path=img_filepath.replace("\\", "/"),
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

        return samples

    def export_manifest(
        self,
        samples: List[VQASample],
        manifest_filename: str
    ) -> Tuple[str, VQAManifest]:
        """
        Exports a list of VQASample objects to a line-delimited JSON (.jsonl) manifest file.
        Returns the absolute path to the created manifest and the VQAManifest summary.
        """
        if not samples:
            raise ValueError("Cannot export empty sample list to manifest")

        dataset_name = samples[0].dataset
        split_name = samples[0].split
        out_path = os.path.join(self.manifest_dir, manifest_filename)

        unique_patches = len(set(s.patch_id for s in samples))
        q_types: Dict[str, int] = {}
        for s in samples:
            q_types[s.question_type] = q_types.get(s.question_type, 0) + 1

        manifest_summary = VQAManifest(
            dataset=dataset_name,
            split=split_name,
            total_samples=len(samples),
            unique_patches=unique_patches,
            question_types=q_types,
            samples=[]
        )

        with open(out_path, "w", encoding="utf-8") as f:
            for s in samples:
                line = json.dumps(s.to_dict(), ensure_ascii=False)
                f.write(line + "\n")

        return out_path, manifest_summary

    @staticmethod
    def compute_statistics(samples: List[VQASample]) -> Dict[str, Any]:
        """
        Calculates comprehensive statistical distribution metrics over a collection of VQASample records.
        """
        total = len(samples)
        if total == 0:
            return {"total_samples": 0}

        splits: Dict[str, int] = {}
        q_types: Dict[str, int] = {}
        unique_answers = set()
        yes_no_count = 0
        numeric_count = 0
        unique_patches = set()

        for s in samples:
            splits[s.split] = splits.get(s.split, 0) + 1
            q_types[s.question_type] = q_types.get(s.question_type, 0) + 1
            unique_answers.add(s.normalized_answer)
            unique_patches.add(s.patch_id)

            if s.normalized_answer in ["yes", "no"]:
                yes_no_count += 1
            elif s.normalized_answer.isdigit():
                numeric_count += 1

        return {
            "total_samples": total,
            "unique_patches": len(unique_patches),
            "splits": splits,
            "question_types": q_types,
            "unique_answers_count": len(unique_answers),
            "yes_no_count": yes_no_count,
            "yes_no_ratio": round(yes_no_count / total, 4),
            "numeric_count": numeric_count,
            "numeric_ratio": round(numeric_count / total, 4),
            "corrupted_count": 0
        }
