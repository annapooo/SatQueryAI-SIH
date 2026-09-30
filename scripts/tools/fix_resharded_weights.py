"""
SatQuery AI - Fix Resharded Weights with Clean NumPy Memory Buffers
"""

import os
import glob
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

def fix_shards():
    snapshot_dir = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
    shard_files = sorted(glob.glob(os.path.join(snapshot_dir, "model-*.safetensors")))

    print(f"Fixing {len(shard_files)} shards in {snapshot_dir}...")

    for sf in shard_files:
        filename = os.path.basename(sf)
        tmp_path = sf + ".tmp"

        clean_tensors = {}
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in f.keys():
                # Clone tensor into pure detached memory buffer
                t = f.get_tensor(k)
                clean_tensors[k] = t.clone().detach()

        save_file(clean_tensors, tmp_path)
        os.replace(tmp_path, sf)
        print(f"  Fixed {filename} ({len(clean_tensors)} tensors, {os.path.getsize(sf) / (1024**2):.2f} MB)")

    print("[SUCCESS] All shards cleanly reconstructed with independent memory buffers.")

if __name__ == "__main__":
    fix_shards()
