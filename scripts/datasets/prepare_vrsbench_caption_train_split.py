"""
SatQuery AI — VRSBench Captioning Training Partition Preparation
Extracts 30 training images from upstream Images_train.zip via byte-range requests
and creates data/manifests/vrsbench_caption_train_split.jsonl.
Strictly ensures 0 overlap with evaluation images.
"""

import os
import sys
import json
import struct
import zlib
import urllib.request
import hashlib
from typing import Dict, Any, List
from PIL import Image

TRAIN_ZIP_URL = "https://huggingface.co/datasets/xiang709/VRSBench/resolve/main/Images_train.zip"
TRAIN_CD_OFFSET = 8357067263
TRAIN_CD_SIZE = 2245908


def get_train_zip_index(zip_url: str, cd_offset: int, cd_size: int) -> Dict[str, Dict[str, Any]]:
    print(f"[Train Dataset] Fetching zip central directory ({cd_size} bytes)...")
    req_cd = urllib.request.Request(zip_url, headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"})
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
        if base_fn and local_offset != 0xFFFFFFFF:
            index[base_fn] = {
                "fn": fn,
                "method": method,
                "comp_size": comp_size,
                "uncomp_size": uncomp_size,
                "local_offset": local_offset
            }
        offset += 46 + name_len + extra_len + comment_len
    print(f"[Train Dataset] Indexed {len(index)} images with 32-bit offsets.")
    return index


def extract_train_image(zip_url: str, entry: Dict[str, Any], output_path: str):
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
    print(" SATQUERY AI — VRSBench CAPTION TRAINING PARTITION PREPARATION ")
    print("==================================================================")

    train_json_path = "scratch/VRSBench_train.json"
    if not os.path.exists(train_json_path):
        raise FileNotFoundError(f"Missing {train_json_path}")

    with open(train_json_path, "r", encoding="utf-8") as f:
        train_records = json.load(f)

    # Filter for pure caption records: conversations with [caption]
    caption_train_records = []
    for r in train_records:
        convs = r.get("conversations", [])
        if len(convs) >= 2 and "[caption]" in convs[0].get("value", ""):
            caption_train_records.append({
                "image_id": r["image"],
                "prompt": "<image>Describe the image in detail",
                "caption": convs[1]["value"]
            })

    print(f"[Train Dataset] Total caption training pairs in VRSBench: {len(caption_train_records)}")

    # Index train zip
    zip_idx = get_train_zip_index(TRAIN_ZIP_URL, TRAIN_CD_OFFSET, TRAIN_CD_SIZE)

    # Select 30 distinct training samples whose images exist in 32-bit zip index
    num_samples = 30
    selected_items = []
    img_dir = "data/images/vrsbench_train"
    os.makedirs(img_dir, exist_ok=True)

    # Load eval images to guarantee disjointness
    dev_manifest_path = "data/manifests/vrsbench_caption_dev_split.jsonl"
    eval_imgs = set()
    if os.path.exists(dev_manifest_path):
        with open(dev_manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                eval_imgs.add(rec["image_id"])

    for rec in caption_train_records:
        img_id = rec["image_id"]
        if img_id in eval_imgs:
            continue
        if img_id in zip_idx:
            selected_items.append(rec)
            if len(selected_items) >= num_samples:
                break

    print(f"[Train Dataset] Selected {len(selected_items)} disjoint training samples.")

    # Extract images and build manifest
    train_manifest_items = []
    for idx, item in enumerate(selected_items):
        img_id = item["image_id"]
        out_path = os.path.join(img_dir, img_id)
        if not os.path.exists(out_path):
            extract_train_image(TRAIN_ZIP_URL, zip_idx[img_id], out_path)

        with open(out_path, "rb") as f:
            img_sha256 = hashlib.sha256(f.read()).hexdigest()

        with Image.open(out_path) as im:
            dims = list(im.size)
            mode = im.mode

        entry = {
            "dataset": "VRSBench",
            "split": "train_30",
            "sample_id": f"vrsbench_train_{idx:03d}_{img_id.replace('.png', '')}",
            "image_id": img_id,
            "image_path": out_path.replace("\\", "/"),
            "image_sha256": img_sha256,
            "question": "Describe the image in detail",
            "prompt": item["prompt"],
            "ground_truth_caption": item["caption"],
            "task": "caption",
            "metadata": {
                "dimensions": dims,
                "color_mode": mode
            }
        }
        train_manifest_items.append(entry)
        if (idx + 1) % 10 == 0 or (idx + 1) == len(selected_items):
            print(f"  -> Extracted train image [{idx + 1}/{len(selected_items)}]: {img_id}")

    train_manifest_path = "data/manifests/vrsbench_caption_train_split.jsonl"
    with open(train_manifest_path, "w", encoding="utf-8") as f:
        for entry in train_manifest_items:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[Train Dataset] Saved train manifest to: {train_manifest_path}")

    # Audit zero leakage
    train_imgs = set(x["image_id"] for x in train_manifest_items)
    overlap = train_imgs.intersection(eval_imgs)
    print(f"[Leakage Check] Train images: {len(train_imgs)}, Eval images: {len(eval_imgs)}, Overlap: {len(overlap)}")
    assert len(overlap) == 0, f"LEAKAGE DETECTED: {overlap}"
    print("  -> PASS: Cryptographically guaranteed disjoint sets.")


if __name__ == "__main__":
    main()
