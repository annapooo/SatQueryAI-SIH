"""
SatQuery AI — VRSBench Visual Grounding Dataset & Manifest Preparation
Task 7.19 — Text-Guided Grounding

1. Reads official VRSBench referring evaluation annotations (scratch/VRSBench_EVAL_referring.json - 16,159 samples).
2. Generates data/manifests/vrsbench_grounding_official_manifest.jsonl (index of all 16,159 official records).
3. Generates data/manifests/vrsbench_grounding_dev_split.jsonl (83 samples matching local validated eval images).
4. Extracts referring training samples from scratch/VRSBench_train.json for local train images.
5. Generates data/manifests/vrsbench_grounding_train_split.jsonl.
6. Performs cryptographic image-level and sample-level leakage audit.
"""

import os
import sys
import json
import re
import hashlib
from typing import Dict, List, Any

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath("."))
from eval.common.manifest import load_manifest, compute_file_sha256


def save_manifest(items: List[Dict[str, Any]], filepath: str):
    with open(filepath, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def parse_vrsbench_box(box_str: str) -> List[int]:
    """Extracts 4 integers from VRSBench box string '{<c0><c1><c2><c3>}'."""
    nums = [int(n) for n in re.findall(r"\d+", box_str)]
    return nums[:4]


def main():
    print("==================================================================")
    print(" SATQUERY AI — VRSBench GROUNDING DATASET PREPARATION ")
    print("==================================================================")

    eval_json_path = "scratch/VRSBench_EVAL_referring.json"
    if not os.path.exists(eval_json_path):
        from huggingface_hub import hf_hub_download
        print(f"[Dataset] Downloading VRSBench_EVAL_referring.json from Hugging Face...")
        eval_json_path = hf_hub_download(
            repo_id="xiang709/VRSBench",
            filename="VRSBench_EVAL_referring.json",
            repo_type="dataset",
            local_dir="scratch"
        )

    with open(eval_json_path, "r", encoding="utf-8") as f:
        eval_records = json.load(f)
    print(f"[Dataset] Loaded {len(eval_records)} official VRSBench referring evaluation records.")

    os.makedirs("data/manifests", exist_ok=True)

    # 1. Export full official evaluation manifest index
    official_manifest_path = "data/manifests/vrsbench_grounding_official_manifest.jsonl"
    official_items = []
    for idx, rec in enumerate(eval_records):
        gt_box = parse_vrsbench_box(rec.get("ground_truth", ""))
        item = {
            "dataset": "VRSBench",
            "split": "official_eval",
            "sample_id": f"vrsbench_grounding_eval_{idx:05d}",
            "question_id": rec.get("question_id", idx),
            "image_id": rec["image_id"],
            "image_path": f"data/images/vrsbench_eval/{rec['image_id']}",
            "query": rec.get("question", ""),
            "ground_truth_raw": rec.get("ground_truth", ""),
            "ground_truth_box": gt_box,
            "obj_cls": rec.get("obj_cls", ""),
            "obj_corner": rec.get("obj_corner", []),
            "is_unique": rec.get("unique", False),
            "size_group": rec.get("size_group", ""),
            "task": "grounding"
        }
        official_items.append(item)

    save_manifest(official_items, official_manifest_path)
    print(f"[Dataset] Saved {len(official_items)} records to {official_manifest_path}")

    # 2. Export local development evaluation split (matching local validated images)
    local_eval_dir = "data/images/vrsbench_eval"
    local_eval_images = set(os.listdir(local_eval_dir)) if os.path.exists(local_eval_dir) else set()
    print(f"[Dataset] Found {len(local_eval_images)} local evaluation images in {local_eval_dir}")

    dev_manifest_path = "data/manifests/vrsbench_grounding_dev_split.jsonl"
    dev_items = []
    for item in official_items:
        if item["image_id"] in local_eval_images:
            img_full_path = os.path.join(local_eval_dir, item["image_id"])
            item_dev = dict(item)
            item_dev["split"] = "dev_evaluation"
            item_dev["image_path"] = img_full_path.replace("\\", "/")
            item_dev["image_sha256"] = compute_file_sha256(img_full_path)
            dev_items.append(item_dev)

    save_manifest(dev_items, dev_manifest_path)
    print(f"[Dataset] Saved {len(dev_items)} dev evaluation records to {dev_manifest_path}")

    # 3. Prepare training split from scratch/VRSBench_train.json matching local train images
    train_json_path = "scratch/VRSBench_train.json"
    if not os.path.exists(train_json_path):
        raise FileNotFoundError(f"VRSBench_train.json not found at {train_json_path}")

    with open(train_json_path, "r", encoding="utf-8") as f:
        train_raw = json.load(f)
    print(f"[Dataset] Loaded {len(train_raw)} items from {train_json_path}")

    local_train_dir = "data/images/vrsbench_train"
    local_train_images = set(os.listdir(local_train_dir)) if os.path.exists(local_train_dir) else set()
    print(f"[Dataset] Found {len(local_train_images)} local train images in {local_train_dir}")

    train_manifest_path = "data/manifests/vrsbench_grounding_train_split.jsonl"
    train_items = []
    sample_counter = 0

    for item in train_raw:
        img_id = item.get("image", "")
        if img_id not in local_train_images:
            continue
        img_full_path = os.path.join(local_train_dir, img_id)
        if not os.path.exists(img_full_path):
            continue

        convs = item.get("conversations", [])
        for i in range(0, len(convs), 2):
            user_msg = convs[i].get("value", "")
            asst_msg = convs[i + 1].get("value", "") if i + 1 < len(convs) else ""
            if "[refer]" in user_msg and "{" in asst_msg:
                # Extract query phrase inside <p>...</p>
                phrase_match = re.search(r"<p>(.*?)</p>", user_msg)
                query_phrase = phrase_match.group(1).strip() if phrase_match else ""
                gt_box = parse_vrsbench_box(asst_msg)

                if query_phrase and len(gt_box) == 4:
                    train_rec = {
                        "dataset": "VRSBench",
                        "split": "train",
                        "sample_id": f"vrsbench_grounding_train_{sample_counter:04d}",
                        "image_id": img_id,
                        "image_path": img_full_path.replace("\\", "/"),
                        "image_sha256": compute_file_sha256(img_full_path),
                        "query": query_phrase,
                        "ground_truth_raw": asst_msg.strip(),
                        "ground_truth_box": gt_box,
                        "prompt": user_msg.strip(),
                        "task": "grounding"
                    }
                    train_items.append(train_rec)
                    sample_counter += 1

    save_manifest(train_items, train_manifest_path)
    print(f"[Dataset] Saved {len(train_items)} training records to {train_manifest_path}")

    # 4. Rigorous Leakage Audit
    print("[Dataset] Auditing Train/Evaluation Leakage...")
    train_img_ids = set(r["image_id"] for r in train_items)
    dev_img_ids = set(r["image_id"] for r in dev_items)
    official_eval_img_ids = set(r["image_id"] for r in official_items)

    dev_leak = train_img_ids.intersection(dev_img_ids)
    official_leak = train_img_ids.intersection(official_eval_img_ids)

    assert len(dev_leak) == 0, f"FATAL: Train/Dev image overlap: {dev_leak}"
    assert len(official_leak) == 0, f"FATAL: Train/Official image overlap: {official_leak}"

    train_hashes = set(r["image_sha256"] for r in train_items)
    dev_hashes = set(r["image_sha256"] for r in dev_items)
    hash_leak = train_hashes.intersection(dev_hashes)
    assert len(hash_leak) == 0, f"FATAL: Train/Dev SHA-256 collision: {hash_leak}"

    print(f"[Dataset] Leakage Audit: PERFECT PASS (0 shared images, 0 shared SHA-256 hashes).")
    print("==================================================================")


if __name__ == "__main__":
    main()
