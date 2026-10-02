"""
SatQuery AI - Task 7.16: RSVQA Zero-Shot Transfer Baseline & Diagnostic
Evaluates Base PaliGemma 2 vs. BigEarthNet-Adapted PaliGemma 2 on held-out RSVQA validation samples.
"""

import os
import sys
import gc
import json
import time
from typing import Dict, List, Any
from collections import Counter

import torch
from PIL import Image
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel

sys.path.insert(0, os.path.abspath("."))
from scripts.training.run_rsvqa_qlora_training import normalize_rsvqa_answer

VAL_MANIFEST = "data/manifests/rsvqa_lr_val_split.jsonl"
ADAPTER_PATH = "outputs/checkpoints/qlora_bigearthnet_adaptation_scaled_v1"
SNAPSHOT_DIR = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
MODEL_ID = SNAPSHOT_DIR if os.path.exists(os.path.join(SNAPSHOT_DIR, "config.json")) else "google/paligemma2-3b-pt-224"

OUT_BASE_JSON = "results/task_7_16_rsvqa_zero_shot_base.json"
OUT_BEN_JSON = "results/task_7_16_rsvqa_zero_shot_bigearthnet.json"
OUT_COMPARE_JSON = "results/task_7_16_rsvqa_transfer_comparison.json"
OUT_SAMPLES_JSON = "results/task_7_16_rsvqa_samples.json"


def select_deterministic_validation_subset(val_records: List[Dict[str, Any]], count: int = 100) -> List[Dict[str, Any]]:
    """Select 100 deterministically spaced samples across all 20 validation images."""
    step = len(val_records) / float(count)
    return [val_records[int(i * step)] for i in range(count)]


def evaluate_model_on_rsvqa(
    model,
    processor,
    samples: List[Dict[str, Any]],
    model_tag: str = "Base",
    device: str = "cuda"
) -> Dict[str, Any]:
    """Run genuine neural generation on RSVQA samples and record detailed metrics."""
    model.eval()
    model.config.use_cache = True

    total = len(samples)
    correct_count = 0
    cat_stats = {}
    sample_records = []
    latencies = []
    empty_count = 0
    malformed_count = 0

    print(f"\n--- Running Zero-Shot Evaluation: {model_tag} ({total} samples) ---", flush=True)
    t_start = time.perf_counter()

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
            output = model.generate(
                **inputs,
                max_new_tokens=16,
                do_sample=False,
                repetition_penalty=1.0
            )
            raw_pred = processor.decode(output[0][in_len:], skip_special_tokens=True).strip()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)

        if not raw_pred:
            empty_count += 1
        elif len(raw_pred) > 50:
            malformed_count += 1

        norm_pred = normalize_rsvqa_answer(raw_pred)
        is_correct = (norm_pred == gt)
        if is_correct:
            correct_count += 1
            cat_stats[qt]["correct"] += 1

        sample_records.append({
            "sample_index": idx,
            "sample_id": s.get("sample_id", f"sample_{idx}"),
            "image_path": img_path,
            "image_hash": s["metadata"]["extra"]["image_hash"],
            "question": q,
            "question_type": qt,
            "ground_truth": gt,
            "raw_prediction": raw_pred,
            "normalized_prediction": norm_pred,
            "correct": is_correct,
            "latency_ms": round(dt_ms, 2)
        })

        if (idx + 1) % 25 == 0 or idx == total - 1:
            print(f"  [{model_tag}] Evaluated {idx+1}/{total} samples | Running Acc: {correct_count/(idx+1)*100:.2f}% | Latency: {dt_ms:.1f}ms", flush=True)

    elapsed_total_sec = time.perf_counter() - t_start
    overall_acc = round(correct_count / total * 100.0, 2) if total > 0 else 0.0

    category_accuracies = {}
    for cat, data in sorted(cat_stats.items()):
        category_accuracies[cat] = {
            "accuracy": round(data["correct"] / data["total"] * 100.0, 2) if data["total"] > 0 else 0.0,
            "correct": data["correct"],
            "total": data["total"],
            "percentage_of_set": round(data["total"] / total * 100.0, 2)
        }

    return {
        "model_tag": model_tag,
        "num_samples": total,
        "overall_accuracy": overall_acc,
        "correct_count": correct_count,
        "category_accuracies": category_accuracies,
        "valid_output_rate": round((total - empty_count - malformed_count) / total * 100.0, 2),
        "empty_output_rate": round(empty_count / total * 100.0, 2),
        "malformed_output_rate": round(malformed_count / total * 100.0, 2),
        "median_latency_ms": round(float(torch.tensor(latencies).median().item()), 2) if latencies else 0.0,
        "mean_latency_ms": round(float(torch.tensor(latencies).mean().item()), 2) if latencies else 0.0,
        "total_eval_duration_sec": round(elapsed_total_sec, 2),
        "sample_records": sample_records
    }


def run_prompt_transfer_diagnostic(
    model,
    processor,
    samples: List[Dict[str, Any]],
    device: str = "cuda"
) -> List[Dict[str, Any]]:
    """Compare Prompt A (authentic VQA) vs. Prompt B (BigEarthNet land-cover prompt) on 10 samples."""
    print("\n--- Running Prompt Transfer Diagnostic on 10 Samples ---", flush=True)
    diagnostic_records = []

    for idx, s in enumerate(samples[:10]):
        q = s["question"]
        gt = normalize_rsvqa_answer(s["normalized_answer"])
        img_path = s["image_path"]
        with Image.open(img_path) as im:
            rgb_img = im.convert("RGB")

        # Prompt A: Authentic RSVQA prompt
        prompt_a = f"<image>answer en {q}"
        in_a = processor(text=prompt_a, images=rgb_img, return_tensors="pt").to(device)
        len_a = in_a["input_ids"].shape[-1]
        with torch.no_grad():
            out_a = model.generate(**in_a, max_new_tokens=16, do_sample=False)
            pred_a = processor.decode(out_a[0][len_a:], skip_special_tokens=True).strip()

        # Prompt B: BigEarthNet describe land cover prompt
        prompt_b = "<image>describe land cover"
        in_b = processor(text=prompt_b, images=rgb_img, return_tensors="pt").to(device)
        len_b = in_b["input_ids"].shape[-1]
        with torch.no_grad():
            out_b = model.generate(**in_b, max_new_tokens=35, do_sample=False)
            pred_b = processor.decode(out_b[0][len_b:], skip_special_tokens=True).strip()

        diagnostic_records.append({
            "sample_index": idx,
            "sample_id": s.get("sample_id", f"sample_{idx}"),
            "question": q,
            "ground_truth": gt,
            "prompt_a_vqa_prediction": pred_a,
            "prompt_b_land_cover_prediction": pred_b
        })
        print(f"Diag [{idx+1:02d}] Q: {q} | GT: {gt}", flush=True)
        print(f"    Prompt A (VQA):        '{pred_a}'", flush=True)
        print(f"    Prompt B (Land Cover): '{pred_b}'", flush=True)

    return diagnostic_records


def main():
    print("=" * 80, flush=True)
    print("TASK 7.16: RSVQA ZERO-SHOT TRANSFER BASELINE & PIPELINE PREPARATION", flush=True)
    print("=" * 80, flush=True)

    os.makedirs("results", exist_ok=True)
    os.makedirs("configs", exist_ok=True)

    # 1. Load Validation Data
    with open(VAL_MANIFEST, "r", encoding="utf-8") as f:
        val_records = [json.loads(line) for line in f if line.strip()]
    val_100 = select_deterministic_validation_subset(val_records, count=100)
    print(f"Loaded {len(val_records)} validation samples from {VAL_MANIFEST}.")
    print(f"Selected {len(val_100)} deterministic validation samples across 20 images.", flush=True)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    # 2. Evaluate CLEAN BASE MODEL
    print("\n[Step 1] Loading Clean Base PaliGemma 2...", flush=True)
    base_model = PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16
    )
    base_eval = evaluate_model_on_rsvqa(base_model, processor, val_100, model_tag="Base_PaliGemma2")

    # Serialize Base Results
    with open(OUT_BASE_JSON, "w", encoding="utf-8") as f:
        json.dump(base_eval, f, indent=2)
    print(f"  * Saved {OUT_BASE_JSON} (Base Accuracy: {base_eval['overall_accuracy']}%)", flush=True)

    # Clean Base from VRAM
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Evaluate BIGEARTHNET PRE-ADAPTED MODEL
    print("\n[Step 2] Reloading Fresh Base + BigEarthNet Adapter from outputs/checkpoints/qlora_bigearthnet_adaptation_scaled_v1...", flush=True)
    reloaded_base = PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16
    )
    adapted_model = PeftModel.from_pretrained(reloaded_base, ADAPTER_PATH)
    adapted_eval = evaluate_model_on_rsvqa(adapted_model, processor, val_100, model_tag="BigEarthNet_Adapted")

    # Serialize Adapted Results
    with open(OUT_BEN_JSON, "w", encoding="utf-8") as f:
        json.dump(adapted_eval, f, indent=2)
    print(f"  * Saved {OUT_BEN_JSON} (Adapted Accuracy: {adapted_eval['overall_accuracy']}%)", flush=True)

    # 4. Prompt Transfer Diagnostic (10 samples)
    prompt_diag = run_prompt_transfer_diagnostic(adapted_model, processor, val_100[:10])

    # Clean Adapted from VRAM
    del adapted_model
    del reloaded_base
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Comparative Analysis & Sample Classification
    print("\n[Step 3] Computing Zero-Shot Transfer Deltas and Sample Classification...", flush=True)
    base_samples = base_eval["sample_records"]
    adapt_samples = adapted_eval["sample_records"]

    samples_a_base_wrong_adapt_corr = []
    samples_b_base_corr_adapt_wrong = []
    samples_c_both_corr = []
    samples_d_both_wrong = []

    for idx in range(len(val_100)):
        b_res = base_samples[idx]
        a_res = adapt_samples[idx]
        item = {
            "sample_index": idx,
            "sample_id": b_res["sample_id"],
            "image_path": b_res["image_path"],
            "question": b_res["question"],
            "question_type": b_res["question_type"],
            "ground_truth": b_res["ground_truth"],
            "base_prediction": b_res["normalized_prediction"],
            "adapted_prediction": a_res["normalized_prediction"],
            "base_correct": b_res["correct"],
            "adapted_correct": a_res["correct"]
        }
        if not b_res["correct"] and a_res["correct"]:
            samples_a_base_wrong_adapt_corr.append(item)
        elif b_res["correct"] and not a_res["correct"]:
            samples_b_base_corr_adapt_wrong.append(item)
        elif b_res["correct"] and a_res["correct"]:
            samples_c_both_corr.append(item)
        else:
            samples_d_both_wrong.append(item)

    # Per-category comparison
    cat_comparison = {}
    all_cats = sorted(set(list(base_eval["category_accuracies"].keys()) + list(adapted_eval["category_accuracies"].keys())))
    for cat in all_cats:
        b_acc = base_eval["category_accuracies"].get(cat, {}).get("accuracy", 0.0)
        a_acc = adapted_eval["category_accuracies"].get(cat, {}).get("accuracy", 0.0)
        cat_comparison[cat] = {
            "base_accuracy": b_acc,
            "adapted_accuracy": a_acc,
            "absolute_delta": round(a_acc - b_acc, 2),
            "sample_count": base_eval["category_accuracies"].get(cat, {}).get("total", 0)
        }

    overall_delta = round(adapted_eval["overall_accuracy"] - base_eval["overall_accuracy"], 2)

    # Determine Decision Branch
    if overall_delta > 0.5:
        transfer_conclusion = "TRANSFER_POSITIVE"
        recommended_action = "Retain BigEarthNet adapter as candidate pre-adapted backbone for Stage 2 fine-tuning."
    elif overall_delta < -0.5:
        transfer_conclusion = "TRANSFER_NEGATIVE"
        recommended_action = "Investigate task interference; test dual-adapter or clean-base vs pre-adapted comparative fine-tuning."
    else:
        transfer_conclusion = "TRANSFER_NEUTRAL"
        recommended_action = "Transfer is effectively neutral; proceed to RSVQA-specific fine-tuning comparing both initializations under identical settings."

    print(f"\n================================================================================")
    print(f"ZERO-SHOT TRANSFER RESULTS SUMMARY:")
    print(f"  * Base Accuracy:            {base_eval['overall_accuracy']}% ({base_eval['correct_count']}/100)")
    print(f"  * BigEarthNet-Adapted Acc:  {adapted_eval['overall_accuracy']}% ({adapted_eval['correct_count']}/100)")
    print(f"  * Absolute Transfer Delta:  {overall_delta:+0.2f}%")
    print(f"  * Transfer Conclusion:      {transfer_conclusion}")
    print(f"================================================================================")

    comparison_payload = {
        "task": "TASK 7.16",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "RSVQA-LR (Validation Development Split)",
        "num_evaluated_samples": len(val_100),
        "base_model": MODEL_ID,
        "adapted_checkpoint": ADAPTER_PATH,
        "metrics_summary": {
            "base_accuracy": base_eval["overall_accuracy"],
            "adapted_accuracy": adapted_eval["overall_accuracy"],
            "absolute_delta": overall_delta,
            "base_median_latency_ms": base_eval["median_latency_ms"],
            "adapted_median_latency_ms": adapted_eval["median_latency_ms"],
            "transfer_conclusion": transfer_conclusion,
            "recommendation": recommended_action
        },
        "category_comparison": cat_comparison,
        "sample_classification_counts": {
            "class_a_base_wrong_adapt_corr": len(samples_a_base_wrong_adapt_corr),
            "class_b_base_corr_adapt_wrong": len(samples_b_base_corr_adapt_wrong),
            "class_c_both_corr": len(samples_c_both_corr),
            "class_d_both_wrong": len(samples_d_both_wrong)
        },
        "prompt_transfer_diagnostic": prompt_diag
    }

    with open(OUT_COMPARE_JSON, "w", encoding="utf-8") as f:
        json.dump(comparison_payload, f, indent=2)
    print(f"  * Saved {OUT_COMPARE_JSON}", flush=True)

    samples_payload = {
        "class_a_base_wrong_adapt_corr": samples_a_base_wrong_adapt_corr,
        "class_b_base_corr_adapt_wrong": samples_b_base_corr_adapt_wrong,
        "class_c_both_corr": samples_c_both_corr,
        "class_d_both_wrong": samples_d_both_wrong
    }
    with open(OUT_SAMPLES_JSON, "w", encoding="utf-8") as f:
        json.dump(samples_payload, f, indent=2)
    print(f"  * Saved {OUT_SAMPLES_JSON}", flush=True)

    print("\n" + "=" * 80)
    print("TASK 7.16 ZERO-SHOT TRANSFER EXPERIMENT COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()
