"""
SatQuery AI — VRSBench Captioning Dataset & Manifest Preparation
1. Reads official VRSBench evaluation annotations (VRSBench_EVAL_Cap.json - 9,350 samples).
2. Deterministically samples a 50-sample development evaluation partition.
3. Fetches the exact authentic images from upstream Images_val.zip via byte-range requests.
4. Generates data/manifests/vrsbench_caption_dev_split.jsonl.
5. Generates data/manifests/vrsbench_caption_official_manifest.jsonl (index of all 9,350 official records).
6. Audits train/eval image disjointness against VRSBench_train.json.
"""

import os
import sys
import json
import struct
import zlib
import urllib.request
import hashlib
from typing import Dict, List, Any
from PIL import Image

VAL_ZIP_URL = "https://huggingface.co/datasets/xiang709/VRSBench/resolve/main/Images_val.zip"
VAL_ZIP_SIZE = 3976656668
VAL_CD_OFFSET = 3975693529


def get_zip_index(zip_url: str, cd_offset: int, zip_size: int) -> Dict[str, Dict[str, Any]]:
    print(f"[Dataset] Fetching zip central directory from byte {cd_offset}...")
    req_cd = urllib.request.Request(zip_url, headers={"Range": f"bytes={cd_offset}-{zip_size-1}"})
    with urllib.request.urlopen(req_cd) as resp:
        cd_bytes = resp.read()

    offset = 0
    index = {}
    while offset < len(cd_bytes):
        if cd_bytes[offset:offset+4] != b"PK\x01\x02":
            break
        method = struct.unpack("<H", cd_bytes[offset+10:offset+12])[0]
        comp_size = struct.unpack("<I", cd_bytes[offset+20:offset+24])[0]
        uncomp_size = struct.unpack("<I", cd_bytes[offset+24:offset+28])[0]
        name_len = struct.unpack("<H", cd_bytes[offset+28:offset+30])[0]
        extra_len = struct.unpack("<H", cd_bytes[offset+30:offset+32])[0]
        comment_len = struct.unpack("<H", cd_bytes[offset+32:offset+34])[0]
        local_offset = struct.unpack("<I", cd_bytes[offset+42:offset+46])[0]
        fn = cd_bytes[offset+46:offset+46+name_len].decode("utf-8", errors="ignore")
        base_fn = os.path.basename(fn)
        if base_fn:
            index[base_fn] = {
                "fn": fn,
                "method": method,
                "comp_size": comp_size,
                "uncomp_size": uncomp_size,
                "local_offset": local_offset
            }
        offset += 46 + name_len + extra_len + comment_len
    print(f"[Dataset] Indexed {len(index)} images from remote zip.")
    return index


def extract_image(zip_url: str, entry: Dict[str, Any], output_path: str):
    start = entry["local_offset"]
    end = start + 30 + 1000 + entry["comp_size"]
    req = urllib.request.Request(zip_url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req) as resp:
        raw = resp.read()
    nl = struct.unpack("<H", raw[26:28])[0]
    el = struct.unpack("<H", raw[28:30])[0]
    cdata = raw[30+nl+el : 30+nl+el+entry["comp_size"]]
    data = zlib.decompress(cdata, -15) if entry["method"] == 8 else cdata
    with open(output_path, "wb") as f:
        f.write(data)


def main():
    print("==================================================================")
    print(" SATQUERY AI — VRSBench CAPTIONING DATASET PREPARATION ")
    print("==================================================================")

    eval_json_path = "scratch/VRSBench_EVAL_Cap.json"
    if not os.path.exists(eval_json_path):
        from huggingface_hub import hf_hub_download
        eval_json_path = hf_hub_download(repo_id="xiang709/VRSBench", filename="VRSBench_EVAL_Cap.json", repo_type="dataset", local_dir="scratch")

    with open(eval_json_path, "r", encoding="utf-8") as f:
        eval_records = json.load(f)
    print(f"[Dataset] Loaded {len(eval_records)} official VRSBench caption evaluation records.")

    # 1. Export full official index
    os.makedirs("data/manifests", exist_ok=True)
    official_manifest_path = "data/manifests/vrsbench_caption_official_manifest.jsonl"
    with open(official_manifest_path, "w", encoding="utf-8") as f:
        for idx, rec in enumerate(eval_records):
            item = {
                "dataset": "VRSBench",
                "split": "official_eval",
                "sample_id": f"vrsbench_cap_eval_{idx:05d}",
                "image_id": rec["image_id"],
                "image_path": f"data/images/vrsbench_eval/{rec['image_id']}",
                "question": rec.get("question", "Describe the image in detail"),
                "ground_truth_caption": rec.get("ground_truth", ""),
                "task": "caption",
                "metadata": {
                    "source": rec.get("dataset", "RSBench"),
                    "question_id": rec.get("question_id", idx),
                    "original_index": idx
                }
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[Dataset] Saved full official index manifest ({len(eval_records)} records) to: {official_manifest_path}")

    # 2. Deterministically select a 50-sample development evaluation partition
    sample_count = 50
    step = len(eval_records) / float(sample_count)
    selected_indices = [int(i * step) for i in range(sample_count)]
    dev_records = [eval_records[i] for i in selected_indices]
    print(f"[Dataset] Selected {len(dev_records)} deterministically spaced samples for dev evaluation partition.")

    # 3. Download and extract physical images for the dev partition
    img_dir = "data/images/vrsbench_eval"
    os.makedirs(img_dir, exist_ok=True)
    zip_idx = get_zip_index(VAL_ZIP_URL, VAL_CD_OFFSET, VAL_ZIP_SIZE)

    dev_manifest_items = []
    print(f"[Dataset] Extracting {len(dev_records)} high-resolution images to {img_dir}...")
    for idx, rec in enumerate(dev_records):
        img_id = rec["image_id"]
        out_img_path = os.path.join(img_dir, img_id)
        if not os.path.exists(out_img_path):
            if img_id in zip_idx:
                extract_image(VAL_ZIP_URL, zip_idx[img_id], out_img_path)
            else:
                print(f"[WARNING] Image {img_id} not found in zip index!")
                continue

        # Compute SHA256 of extracted image
        with open(out_img_path, "rb") as f:
            img_sha256 = hashlib.sha256(f.read()).hexdigest()

        # Verify image opens properly
        with Image.open(out_img_path) as im:
            dims = list(im.size)
            mode = im.mode

        item = {
            "dataset": "VRSBench",
            "split": "dev_evaluation_50",
            "sample_id": f"vrsbench_dev_{idx:03d}_{img_id.replace('.png', '')}",
            "image_id": img_id,
            "image_path": out_img_path.replace("\\", "/"),
            "image_sha256": img_sha256,
            "question": rec.get("question", "Describe the image in detail"),
            "ground_truth_caption": rec.get("ground_truth", ""),
            "task": "caption",
            "metadata": {
                "dimensions": dims,
                "color_mode": mode,
                "original_index": selected_indices[idx],
                "source": rec.get("dataset", "RSBench")
            }
        }
        dev_manifest_items.append(item)
        if (idx + 1) % 10 == 0 or (idx + 1) == len(dev_records):
            print(f"  -> Extracted {idx + 1}/{len(dev_records)} images.")

    dev_manifest_path = "data/manifests/vrsbench_caption_dev_split.jsonl"
    with open(dev_manifest_path, "w", encoding="utf-8") as f:
        for item in dev_manifest_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[Dataset] Saved development partition manifest ({len(dev_manifest_items)} samples) to: {dev_manifest_path}")

    # 4. Leakage audit against training set
    train_json_path = "scratch/VRSBench_train.json"
    if os.path.exists(train_json_path):
        with open(train_json_path, "r", encoding="utf-8") as f:
            train_recs = json.load(f)
        train_imgs = set(x["image"] for x in train_recs)
        dev_imgs = set(x["image_id"] for x in dev_manifest_items)
        leakage = dev_imgs.intersection(train_imgs)
        print(f"[Leakage Audit] Dev images: {len(dev_imgs)}, Train images: {len(train_imgs)}, Overlap: {len(leakage)}")
        assert len(leakage) == 0, f"Data leakage detected! Overlapping images: {leakage}"
        print("  -> PASS: ZERO LEAKAGE CONFIRMED between VRSBench dev evaluation and train partition.")

    print("==================================================================")
    print(" DATASET PREPARATION COMPLETE ")
    print("==================================================================")


if __name__ == "__main__":
    main()
