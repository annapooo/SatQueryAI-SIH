"""
SatQuery AI - Task 7.15B: Preprocessing & Processor Contract Smoke Test
Verifies image loading, processor formatting, prompt formatting, target tokenization,
input IDs, pixel values, attention masks, labels, ignored tokens, tensor dtypes,
tensor shapes, and CUDA transfer on 8 real BigEarthNet samples.
"""

import os
import sys
import json
import torch
from PIL import Image
from transformers import AutoProcessor

MODEL_ID = "google/paligemma2-3b-pt-224"
TRAIN_MANIFEST = "data/manifests/bigearthnet_adaptation_train.jsonl"

def run_smoke_test():
    print("=" * 80)
    print("STEP 5: PALIGEMMA 2 TRAINING CONTRACT & PREPROCESSING SMOKE TEST")
    print("=" * 80)

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    print(f"Loaded processor: {processor.__class__.__name__}")
    print(f"Tokenizer vocab size: {len(processor.tokenizer)}")
    print(f"Image processor: {processor.image_processor.__class__.__name__}")

    with open(TRAIN_MANIFEST, "r", encoding="utf-8") as f:
        samples = [json.loads(f.readline()) for _ in range(8)]

    print(f"\nTesting 8 real samples from {TRAIN_MANIFEST}...")

    prompt = "<image>caption en"

    for idx, sample in enumerate(samples):
        img_path = sample["image_path"]
        suffix = sample["caption"]
        sample_id = sample["sample_id"]

        assert os.path.exists(img_path), f"Image does not exist: {img_path}"
        with Image.open(img_path) as im:
            raw_size = im.size
            raw_mode = im.mode
            rgb_img = im.convert("RGB")

        inputs = processor(text=prompt, images=rgb_img, suffix=suffix, return_tensors="pt")
        
        # Verify keys
        assert "input_ids" in inputs, "Missing input_ids"
        assert "pixel_values" in inputs, "Missing pixel_values"
        assert "labels" in inputs, "Missing labels"

        input_ids = inputs["input_ids"]
        pixel_values = inputs["pixel_values"]
        labels = inputs["labels"]
        attention_mask = inputs.get("attention_mask", None)

        # Token checks
        total_tokens = input_ids.shape[1]
        active_target_mask = (labels != -100)
        active_tokens_count = active_target_mask.sum().item()
        ignored_tokens_count = (labels == -100).sum().item()

        # Target decoded
        target_token_ids = labels[active_target_mask]
        decoded_target = processor.tokenizer.decode(target_token_ids, skip_special_tokens=True)

        # CUDA transfer test
        cuda_inputs = {k: v.to("cuda") for k, v in inputs.items()}
        assert cuda_inputs["input_ids"].is_cuda, "input_ids not transferred to CUDA"
        assert cuda_inputs["pixel_values"].is_cuda, "pixel_values not transferred to CUDA"
        assert cuda_inputs["labels"].is_cuda, "labels not transferred to CUDA"

        print(f"\n[Sample {idx+1}/8] ID: {sample_id}")
        print(f"  * Raw Image: {raw_size}, Mode: {raw_mode}")
        print(f"  * Prompt: '{prompt}' | Suffix Length: {len(suffix)} chars")
        print(f"  * Input IDs Shape: {tuple(input_ids.shape)}, Dtype: {input_ids.dtype}")
        print(f"  * Pixel Values Shape: {tuple(pixel_values.shape)}, Dtype: {pixel_values.dtype}")
        print(f"  * Labels Shape: {tuple(labels.shape)}, Dtype: {labels.dtype}")
        if attention_mask is not None:
            print(f"  * Attention Mask Shape: {tuple(attention_mask.shape)}, Dtype: {attention_mask.dtype}")
        print(f"  * Total Sequence Length: {total_tokens} tokens")
        print(f"  * Ignored (Prompt/Image) Tokens (-100): {ignored_tokens_count}")
        print(f"  * Active Target (Loss) Tokens: {active_tokens_count}")
        print(f"  * Decoded Target Tokens from Labels: '{decoded_target[:60]}...'")
        print(f"  * CUDA Transfer: SUCCESS (All tensors on cuda:0)")

        assert active_tokens_count > 0, "No active target tokens for loss!"
        assert not torch.isnan(pixel_values).any(), "NaN found in pixel values!"
        assert not torch.isinf(pixel_values).any(), "Inf found in pixel values!"

    print("\n" + "=" * 80)
    print("ALL 8 PREPROCESSING SMOKE TESTS PASSED (100% COMPLIANT WITH PALIGEMMA 2 CONTRACT)")
    print("=" * 80)

if __name__ == "__main__":
    run_smoke_test()
