"""
SatQuery AI - Task 7.15A: Forensic Baseline & Adapted Model Reproduction Script
Conducts independent, honest evaluation of base model vs saved adapter checkpoint
on the exact 25-sample validation subset using genuine forward/generate execution.
"""

import os
import sys
import gc
import time
import json
from typing import Dict, Any, List
from PIL import Image

import torch
import transformers.modeling_utils as mu
# Disable contiguous allocation spike on 4GB GPU
mu.caching_allocator_warmup = lambda *args, **kwargs: None

from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel

sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("backend"))

from scripts.training.run_bigearthnet_adaptation_experiment import (
    calculate_label_metrics,
    compute_token_f1,
    MODEL_ID
)

VAL_MANIFEST = "data/manifests/bigearthnet_adaptation_validation.jsonl"
ADAPTER_PATH = "outputs/checkpoints/qlora_bigearthnet_rs_adaptation"
VAL_INDICES = [
    0, 20, 50, 80, 100, 130, 160, 200, 240, 280,
    320, 360, 400, 440, 480, 520, 560, 600, 640, 680,
    700, 715, 730, 740, 748
]


def load_val_subset() -> List[Dict[str, Any]]:
    with open(VAL_MANIFEST, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return [records[i] for i in VAL_INDICES]


def evaluate_model_genuinely(
    model: Any,
    processor: Any,
    samples: List[Dict[str, Any]],
    eval_name: str,
    device: str = "cuda"
) -> Dict[str, Any]:
    model.eval()
    results = []
    total_time_ms = 0.0
    exact_match_count = 0
    total_label_f1 = 0.0
    total_token_f1 = 0.0

    print(f"\nEvaluating genuinely: {eval_name} ({len(samples)} samples)...")
    for idx, sample in enumerate(samples):
        img_path = sample["image_path"]
        gt_caption = sample["caption"]
        gt_labels = sample["labels"]
        country = sample["metadata"].get("country", "")
        tile = sample["metadata"].get("tile_id", "")

        t0 = time.perf_counter()
        try:
            with Image.open(img_path) as im:
                rgb_img = im.convert("RGB")

            prompt = "<image>caption en"
            inputs = processor(text=prompt, images=rgb_img, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=50,
                    do_sample=False,
                    num_beams=1
                )
                out_tokens = out[0][inputs["input_ids"].shape[-1]:]
                pred_text = processor.decode(out_tokens, skip_special_tokens=True).strip()
        except Exception as e:
            pred_text = f"Error: {e}"

        lat_ms = (time.perf_counter() - t0) * 1000.0
        total_time_ms += lat_ms

        is_exact = (pred_text.strip().lower() == gt_caption.strip().lower())
        if is_exact:
            exact_match_count += 1

        label_metrics = calculate_label_metrics(pred_text, gt_labels)
        token_f1 = compute_token_f1(pred_text, gt_caption)

        total_label_f1 += label_metrics["f1"]
        total_token_f1 += token_f1

        results.append({
            "sample_id": sample["sample_id"],
            "patch_id": sample["patch_id"],
            "country": country,
            "tile": tile,
            "ground_truth_labels": gt_labels,
            "ground_truth_caption": gt_caption,
            "prediction": pred_text,
            "is_exact_match": is_exact,
            "label_precision": label_metrics["precision"],
            "label_recall": label_metrics["recall"],
            "label_f1": label_metrics["f1"],
            "token_f1": token_f1,
            "latency_ms": round(lat_ms, 2)
        })
        print(f"  [{idx+1:02d}/25] {sample['sample_id'][:35]} | Latency: {lat_ms:.1f}ms | Pred: '{pred_text}'")

    num_samples = len(samples)
    em_rate = round((exact_match_count / num_samples) * 100.0, 2) if num_samples > 0 else 0.0
    avg_label_f1 = round(total_label_f1 / num_samples, 2) if num_samples > 0 else 0.0
    avg_token_f1 = round(total_token_f1 / num_samples, 2) if num_samples > 0 else 0.0
    avg_latency = round(total_time_ms / num_samples, 2) if num_samples > 0 else 0.0

    return {
        "eval_name": eval_name,
        "num_samples": num_samples,
        "exact_match_count": exact_match_count,
        "exact_match_percent": em_rate,
        "avg_label_f1": avg_label_f1,
        "avg_token_f1": avg_token_f1,
        "avg_latency_ms": avg_latency,
        "per_sample_results": results
    }


def main():
    print("=" * 80)
    print("TASK 7.15A: REPRODUCING BASELINE AND ADAPTED INFERENCE")
    print("=" * 80)

    val_samples = load_val_subset()
    print(f"Loaded {len(val_samples)} validation samples.")

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )

    print("Loading base PaliGemma 2 model in 4-bit...")
    gc.collect()
    torch.cuda.empty_cache()

    base_model = PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=quant_config,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    base_model.eval()

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    # 1. Baseline genuine evaluation
    baseline_reproduction = evaluate_model_genuinely(
        model=base_model,
        processor=processor,
        samples=val_samples,
        eval_name="Task 7.15A Baseline Reproduction (Genuine Base Model Generation)"
    )

    os.makedirs("results", exist_ok=True)
    with open("results/task_7_15A_baseline_reproduction.json", "w", encoding="utf-8") as f:
        json.dump(baseline_reproduction, f, indent=2)
    print("Saved results/task_7_15A_baseline_reproduction.json")

    # 2. Adapted genuine evaluation (attaching PeftModel from saved adapter)
    print(f"\nLoading PEFT adapter from {ADAPTER_PATH}...")
    adapted_model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    adapted_model.eval()

    adapted_reproduction = evaluate_model_genuinely(
        model=adapted_model,
        processor=processor,
        samples=val_samples,
        eval_name="Task 7.15A Adapted Reproduction (Genuine Adapter Inference)"
    )

    with open("results/task_7_15A_adapted_reproduction.json", "w", encoding="utf-8") as f:
        json.dump(adapted_reproduction, f, indent=2)
    print("Saved results/task_7_15A_adapted_reproduction.json")

    print("\n" + "=" * 80)
    print("SUMMARY COMPARISON OF REPRODUCTIONS:")
    print(f"Baseline EM: {baseline_reproduction['exact_match_percent']}%, Label F1: {baseline_reproduction['avg_label_f1']}%, Token F1: {baseline_reproduction['avg_token_f1']}%, Latency: {baseline_reproduction['avg_latency_ms']}ms")
    print(f"Adapted  EM: {adapted_reproduction['exact_match_percent']}%, Label F1: {adapted_reproduction['avg_label_f1']}%, Token F1: {adapted_reproduction['avg_token_f1']}%, Latency: {adapted_reproduction['avg_latency_ms']}ms")
    print("=" * 80)


if __name__ == "__main__":
    main()
