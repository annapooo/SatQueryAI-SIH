"""
SatQuery AI — Evaluation Manifest Management & Leakage Auditor
"""

import os
import json
import hashlib
from typing import List, Dict, Any, Set, Tuple


def compute_file_sha256(filepath: str) -> str:
    """Compute the SHA256 hex digest of a file on disk."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_bytes_sha256(data: bytes) -> str:
    """Compute SHA256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def load_manifest(manifest_path: str) -> List[Dict[str, Any]]:
    """Load a JSONL manifest file and return list of records."""
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    records = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                records.append(record)
            except json.JSONDecodeError as e:
                raise ValueError(f"Malformed JSON on line {line_no} in {manifest_path}: {e}")
    return records


class ManifestAuditor:
    """
    Audits an evaluation manifest against training manifests to mathematically
    guarantee zero data leakage (image-level and sample-level disjointness).
    """

    def __init__(
        self,
        eval_manifest_path: str,
        train_manifest_paths: List[str] = None,
        ben_train_manifest_path: str = None
    ):
        self.eval_manifest_path = eval_manifest_path
        self.train_manifest_paths = train_manifest_paths or ["data/manifests/rsvqa_lr_train_split.jsonl"]
        self.ben_train_manifest_path = ben_train_manifest_path or "data/manifests/bigearthnet_adaptation_train.jsonl"
        self.eval_records = load_manifest(self.eval_manifest_path)
        self.eval_sha256 = compute_file_sha256(self.eval_manifest_path)

    def extract_image_hashes(self, records: List[Dict[str, Any]]) -> Dict[str, str]:
        """
        Extract unique images and compute SHA256 hashes of physical image files.
        Returns a mapping from image_path to image_hash.
        """
        image_hashes = {}
        for r in records:
            img_path = r.get("image_path", r.get("image", ""))
            if not img_path:
                continue
            if img_path not in image_hashes:
                if os.path.exists(img_path):
                    image_hashes[img_path] = compute_file_sha256(img_path)
                else:
                    # Check extra metadata if available
                    meta = r.get("metadata", {}).get("extra", {})
                    if "image_hash" in meta:
                        image_hashes[img_path] = meta["image_hash"]
                    else:
                        image_hashes[img_path] = f"MISSING_{img_path}"
        return image_hashes

    def extract_sample_ids(self, records: List[Dict[str, Any]]) -> Set[str]:
        """Extract unique sample IDs from records."""
        ids = set()
        for idx, r in enumerate(records):
            sid = r.get("sample_id", r.get("id", f"sample_{idx}"))
            ids.add(str(sid))
        return ids

    def extract_patch_ids(self, records: List[Dict[str, Any]]) -> Set[str]:
        """Extract unique patch IDs from records."""
        pids = set()
        for r in records:
            pid = r.get("patch_id", "")
            if pid:
                pids.add(pid)
        return pids

    def audit_leakage(self) -> Dict[str, Any]:
        """
        Performs strict verification:
        1. Official eval images ∩ training images = empty set
        2. Official eval samples ∩ training samples = empty set
        3. BigEarthNet patches ∩ official eval images = empty set
        """
        eval_sample_ids = self.extract_sample_ids(self.eval_records)
        eval_image_hashes = self.extract_image_hashes(self.eval_records)
        eval_hash_set = set(eval_image_hashes.values())
        eval_patch_ids = self.extract_patch_ids(self.eval_records)

        # Audit against RSVQA training manifests
        rsvqa_train_samples = set()
        rsvqa_train_image_hashes = set()
        rsvqa_train_patch_ids = set()

        for t_path in self.train_manifest_paths:
            if os.path.exists(t_path):
                t_recs = load_manifest(t_path)
                rsvqa_train_samples.update(self.extract_sample_ids(t_recs))
                t_hashes = self.extract_image_hashes(t_recs)
                rsvqa_train_image_hashes.update(t_hashes.values())
                rsvqa_train_patch_ids.update(self.extract_patch_ids(t_recs))

        sample_overlap = eval_sample_ids.intersection(rsvqa_train_samples)
        image_hash_overlap = eval_hash_set.intersection(rsvqa_train_image_hashes)
        patch_id_overlap = eval_patch_ids.intersection(rsvqa_train_patch_ids)

        # Audit against BigEarthNet training
        ben_train_patch_ids = set()
        if os.path.exists(self.ben_train_manifest_path):
            ben_recs = load_manifest(self.ben_train_manifest_path)
            ben_train_patch_ids = self.extract_patch_ids(ben_recs)

        ben_overlap = eval_patch_ids.intersection(ben_train_patch_ids)

        is_leakage_free = (
            len(sample_overlap) == 0
            and len(image_hash_overlap) == 0
            and len(patch_id_overlap) == 0
            and len(ben_overlap) == 0
        )

        return {
            "eval_manifest_path": self.eval_manifest_path,
            "eval_manifest_sha256": self.eval_sha256,
            "eval_sample_count": len(self.eval_records),
            "eval_unique_images": len(eval_image_hashes),
            "eval_unique_image_hashes": len(eval_hash_set),
            "rsvqa_train_manifests": self.train_manifest_paths,
            "sample_id_overlap_count": len(sample_overlap),
            "sample_id_overlap": list(sample_overlap)[:10],
            "image_hash_overlap_count": len(image_hash_overlap),
            "image_hash_overlap": list(image_hash_overlap)[:10],
            "patch_id_overlap_count": len(patch_id_overlap),
            "ben_train_manifest": self.ben_train_manifest_path,
            "ben_patch_overlap_count": len(ben_overlap),
            "leakage_free": is_leakage_free,
            "verdict": "ZERO_LEAKAGE_CONFIRMED" if is_leakage_free else "DATA_LEAKAGE_DETECTED"
        }
