"""
SatQuery AI - Stream Resharder for PaliGemma 2 Safetensors Checkpoint
Splits the 7 shards into clean ~500MB standard safetensors shards using clean numpy buffers.
"""

import os
import sys
import json
import glob
import numpy as np
import torch
from safetensors.torch import save_file, load_file

def reshard_clean():
    snapshot_dir = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
    index_path = os.path.join(snapshot_dir, "model.safetensors.index.json")

    print(f"Loading existing shards from: {snapshot_dir}")
    shard_files = sorted(glob.glob(os.path.join(snapshot_dir, "model-*.safetensors")))
    print(f"Found {len(shard_files)} existing shards.")

    all_tensors = {}
    for sf in shard_files:
        print(f"Reading {os.path.basename(sf)}...")
        # Load tensors into cpu dictionary
        t_dict = load_file(sf, device="cpu")
        for k, v in t_dict.items():
            all_tensors[k] = v

    print(f"Total loaded tensors: {len(all_tensors)}")

    # Remove old shard files
    for sf in shard_files:
        try:
            os.remove(sf)
        except Exception as e:
            print(f"Could not remove {sf}: {e}")

    # Re-save into clean ~500MB shards
    target_shard_size = 500 * 1024 * 1024 # 500MB
    shards = []
    current_shard = {}
    current_size = 0

    for k, tensor in all_tensors.items():
        t_size = tensor.numel() * tensor.element_size()
        if current_size + t_size > target_shard_size and current_shard:
            shards.append(current_shard)
            current_shard = {}
            current_size = 0
        current_shard[k] = tensor
        current_size += t_size

    if current_shard:
        shards.append(current_shard)

    total_shards = len(shards)
    print(f"Creating {total_shards} clean shards of ~500MB each...")

    new_weight_map = {}
    total_bytes = 0

    for idx, shard_dict in enumerate(shards, 1):
        filename = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
        out_path = os.path.join(snapshot_dir, filename)
        save_file(shard_dict, out_path)
        s_size = os.path.getsize(out_path)
        total_bytes += s_size
        print(f"  Saved {filename}: {len(shard_dict)} tensors ({s_size / (1024**2):.2f} MB)")
        for k in shard_dict.keys():
            new_weight_map[k] = filename

    # Update index
    new_index = {
        "metadata": {"total_size": total_bytes},
        "weight_map": new_weight_map
    }
    with open(index_path, "w") as f:
        json.dump(new_index, f, indent=2)

    print(f"[SUCCESS] Index updated at {index_path} with {len(new_weight_map)} keys across {total_shards} shards.")


if __name__ == "__main__":
    reshard_clean()
