"""
SatQuery AI - Task 7.16: RSVQA QLoRA Fine-Tuning Pipeline
Supports future Stage 2 RSVQA fine-tuning from either clean-base or pre-adapted BigEarthNet checkpoints.

CRITICAL GUARD:
TRAINING_ENABLED is set to False by default. This script explicitly refuses to execute gradient updates
until explicitly enabled in subsequent fine-tuning tasks (Task 7.16B).
"""

import os
import sys
import gc
import json
import time
import argparse
from typing import Dict, List, Any, Optional

import torch
from PIL import Image
import yaml
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel, LoraConfig, get_peft_model, prepare_model_for_kbit_training
import bitsandbytes as bnb

CONFIG_PATH = "configs/rsvqa_qlora.yaml"
TRAIN_MANIFEST = "data/manifests/rsvqa_lr_train_split.jsonl"
VAL_MANIFEST = "data/manifests/rsvqa_lr_val_split.jsonl"
OUTPUT_DIR = "outputs/checkpoints/qlora_rsvqa_finetuned_v1"

# STRICT TASK 7.16 SAFETY GUARD
TRAINING_ENABLED = False


def normalize_rsvqa_answer(pred: str) -> str:
    """Normalize prediction to match RSVQA ground-truth convention."""
    p = pred.strip().lower()
    # Strip common punctuation
    p = p.rstrip(".,;!?:")
    p = p.strip()
    return p


def evaluate_rsvqa_subset(
    model,
    processor,
    samples: List[Dict[str, Any]],
    device: str = "cuda",
    max_new_tokens: int = 16
) -> Dict[str, Any]:
    """Evaluate VQA exact match accuracy across question categories."""
    model.eval()
    old_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True

    total = len(samples)
    correct = 0
    cat_stats = {}
    per_sample_results = []
    latencies = []

    for idx, s in enumerate(samples):
        q = s["question"]
        gt = normalize_rsvqa_answer(s["normalized_answer"])
        qt = s.get("question_type", "unknown")

        if qt not in cat_stats:
            cat_stats[qt] = {"correct": 0, "total": 0}
        cat_stats[qt]["total"] += 1

        img_path = s["image_path"]
        with Image.open(img_path) as im:
            rgb_img = im.convert("RGB")

        prompt = f"<image>answer en {q}"
        inputs = processor(text=prompt, images=rgb_img, return_tensors="pt").to(device)
        in_len = inputs["input_ids"].shape[-1]

        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0
            )
            raw_pred = processor.decode(out[0][in_len:], skip_special_tokens=True).strip()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)

        norm_pred = normalize_rsvqa_answer(raw_pred)
        is_correct = (norm_pred == gt)
        if is_correct:
            correct += 1
            cat_stats[qt]["correct"] += 1

        per_sample_results.append({
            "sample_id": s.get("sample_id", f"sample_{idx}"),
            "image_path": img_path,
            "question": q,
            "question_type": qt,
            "ground_truth": gt,
            "raw_prediction": raw_pred,
            "normalized_prediction": norm_pred,
            "correct": is_correct,
            "latency_ms": round(dt_ms, 2)
        })

    model.config.use_cache = old_cache

    overall_acc = (correct / total * 100.0) if total > 0 else 0.0
    category_accuracies = {}
    for cat, data in cat_stats.items():
        category_accuracies[cat] = {
            "accuracy": round(data["correct"] / data["total"] * 100.0, 2) if data["total"] > 0 else 0.0,
            "correct": data["correct"],
            "total": data["total"]
        }

    return {
        "num_samples": total,
        "overall_accuracy": round(overall_acc, 2),
        "correct_count": correct,
        "category_accuracies": category_accuracies,
        "median_latency_ms": round(float(torch.tensor(latencies).median().item()), 2) if latencies else 0.0,
        "per_sample": per_sample_results
    }


def load_model_for_rsvqa(
    init_mode: str = "clean_base",
    adapter_source: Optional[str] = None,
    device: str = "cuda"
):
    """Load model with either fresh LoRA or pre-adapted BigEarthNet adapter."""
    SNAPSHOT_DIR = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
    model_id = SNAPSHOT_DIR if os.path.exists(os.path.join(SNAPSHOT_DIR, "config.json")) else "google/paligemma2-3b-pt-224"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    processor = AutoProcessor.from_pretrained(model_id)

    print(f"[Model Loader] Loading PaliGemma 2 base model ({model_id})...", flush=True)
    base_model = PaliGemmaForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16
    )

    if init_mode == "clean_base":
        print("[Model Loader] Initializing Clean Base with fresh RSVQA LoRA adapter...", flush=True)
        base_model = prepare_model_for_kbit_training(base_model)
        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        model = get_peft_model(base_model, peft_config)
    elif init_mode == "bigearthnet_pre_adapted":
        adapter_path = adapter_source or "outputs/checkpoints/qlora_bigearthnet_adaptation_scaled_v1"
        print(f"[Model Loader] Initializing from BigEarthNet pre-adapted adapter: {adapter_path}...", flush=True)
        model = PeftModel.from_pretrained(base_model, adapter_path)
    else:
        raise ValueError(f"Unknown initialization mode: {init_mode}")

    return model, processor


def run_training_pipeline():
    """Main training execution entrypoint guarded against unintended execution."""
    parser = argparse.ArgumentParser(description="RSVQA QLoRA Fine-Tuning Pipeline")
    parser.add_argument("--config", type=str, default=CONFIG_PATH, help="Path to config yaml")
    parser.add_argument("--enable_training", action="store_true", help="Explicit override flag to enable optimization")
    args = parser.parse_args()

    # Load configuration
    cfg = {}
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

    # Check guard
    is_enabled_in_cfg = cfg.get("training_guard", {}).get("training_enabled", False)
    if not args.enable_training and not is_enabled_in_cfg and not TRAINING_ENABLED:
        print("=" * 80)
        print("TASK 7.16 GUARD ACTIVATED: RSVQA GRADIENT TRAINING IS CURRENTLY DISABLED.")
        print("This task is strictly reserved for pipeline preparation and zero-shot baseline evaluation.")
        print("No optimizer steps or backward passes will be performed.")
        print("=" * 80)
        return

    print("Executing RSVQA Fine-Tuning (Feature enabled for subsequent task)...")
    # Training loop would execute here in Task 7.16B


if __name__ == "__main__":
    run_training_pipeline()
