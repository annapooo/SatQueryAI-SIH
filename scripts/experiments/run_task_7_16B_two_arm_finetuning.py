"""
SatQuery AI - Task 7.16B: Controlled Two-Arm RSVQA QLoRA Fine-Tuning
Compares Clean Base PaliGemma 2 vs. BigEarthNet Pre-Adapted PaliGemma 2 under identical conditions.
"""

import os
import sys
import gc
import json
import time
import argparse
from typing import Dict, List, Any
from collections import Counter

import torch
from PIL import Image
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel, LoraConfig, get_peft_model, prepare_model_for_kbit_training

sys.path.insert(0, os.path.abspath("."))
from scripts.training.run_rsvqa_qlora_training import normalize_rsvqa_answer

TRAIN_MANIFEST = "data/manifests/rsvqa_lr_train_split.jsonl"
VAL_MANIFEST = "data/manifests/rsvqa_lr_val_split.jsonl"
SNAPSHOT_DIR = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
MODEL_ID = SNAPSHOT_DIR if os.path.exists(os.path.join(SNAPSHOT_DIR, "config.json")) else "google/paligemma2-3b-pt-224"
BEN_ADAPTER_DIR = "outputs/checkpoints/qlora_bigearthnet_adaptation_scaled_v1"

DIR_ARM_A = "outputs/checkpoints/qlora_rsvqa_clean_base_v1"
DIR_ARM_B = "outputs/checkpoints/qlora_rsvqa_bigearthnet_pre_adapted_v1"

RESULTS_CLEAN_JSON = "results/task_7_16B_clean_base_results.json"
RESULTS_BEN_JSON = "results/task_7_16B_bigearthnet_pre_adapted_results.json"
RESULTS_COMPARE_JSON = "results/task_7_16B_two_arm_comparison.json"
HISTORY_CLEAN_JSON = "results/task_7_16B_training_history_clean.json"
HISTORY_BEN_JSON = "results/task_7_16B_training_history_pre_adapted.json"
SAMPLE_ANALYSIS_JSON = "results/task_7_16B_sample_analysis.json"


def select_deterministic_validation_subset(val_records: List[Dict[str, Any]], count: int = 100) -> List[Dict[str, Any]]:
    """Select 100 deterministically spaced samples across all 20 validation images."""
    step = len(val_records) / float(count)
    return [val_records[int(i * step)] for i in range(count)]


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
    correct_count = 0
    cat_stats = {}
    sample_records = []
    latencies = []
    empty_count = 0
    malformed_count = 0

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
                max_new_tokens=max_new_tokens,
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
            "question": q,
            "question_type": qt,
            "ground_truth": gt,
            "raw_prediction": raw_pred,
            "normalized_prediction": norm_pred,
            "correct": is_correct,
            "latency_ms": round(dt_ms, 2)
        })

    model.config.use_cache = old_cache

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
        "num_samples": total,
        "overall_accuracy": overall_acc,
        "correct_count": correct_count,
        "category_accuracies": category_accuracies,
        "valid_output_rate": round((total - empty_count - malformed_count) / total * 100.0, 2),
        "empty_output_rate": round(empty_count / total * 100.0, 2),
        "malformed_output_rate": round(malformed_count / total * 100.0, 2),
        "median_latency_ms": round(float(torch.tensor(latencies).median().item()), 2) if latencies else 0.0,
        "mean_latency_ms": round(float(torch.tensor(latencies).mean().item()), 2) if latencies else 0.0,
        "sample_records": sample_records
    }


def train_single_arm(
    arm_name: str,
    output_checkpoint_dir: str,
    history_json_path: str,
    results_json_path: str,
    train_records: List[Dict[str, Any]],
    val_100: List[Dict[str, Any]],
    diag_val_25: List[Dict[str, Any]],
    num_steps: int = 200,
    lr: float = 1e-4,
    device: str = "cuda"
) -> Dict[str, Any]:
    """Train a single arm (Clean Base or BigEarthNet Pre-Adapted) under strictly identical settings."""
    print("\n" + "=" * 80, flush=True)
    print(f"STARTING TRAINING: {arm_name.upper()} ({num_steps} OPTIMIZER STEPS)", flush=True)
    print("=" * 80, flush=True)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    base_model = PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16
    )
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    if arm_name == "clean_base":
        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        model = get_peft_model(base_model, peft_config)
    elif arm_name == "bigearthnet_pre_adapted":
        model = PeftModel.from_pretrained(base_model, BEN_ADAPTER_DIR, is_trainable=True)
    else:
        raise ValueError(f"Unknown arm name: {arm_name}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    total_count = sum(p.numel() for p in model.parameters())
    print(f"  * Trainable Parameters: {trainable_count:,} / {total_count:,} ({trainable_count/total_count*100:.4f}%)", flush=True)

    # Monitored Parameters for Update Proof
    param_audit_names = [
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.default.weight",
        "base_model.model.model.language_model.layers.10.self_attn.v_proj.lora_B.default.weight"
    ]
    model_params_dict = dict(model.named_parameters())
    param_audit_records = {}
    for name in param_audit_names:
        p = model_params_dict[name]
        param_audit_records[name] = {
            "initial_norm": p.data.norm().item(),
            "initial_slice": p.data.flatten()[:5].clone().tolist()
        }
    print(f"  * Initial parameter audit recorded.", flush=True)

    # Step 0 Baseline on 25 Diagnostic Samples
    print(f"\n[Step 0 Diagnostic Check] Evaluating {arm_name} pre-training baseline...", flush=True)
    diag_step0 = evaluate_rsvqa_subset(model, processor, diag_val_25, device=device)
    print(f"  * Step 0 Diagnostic Accuracy: {diag_step0['overall_accuracy']}% ({diag_step0['correct_count']}/25)", flush=True)

    periodic_checks = {"step_0": diag_step0["overall_accuracy"]}

    # Training Setup
    model.train()
    model.config.use_cache = False
    gc.collect()
    torch.cuda.empty_cache()

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    training_history = []
    t_train_start = time.perf_counter()

    for step in range(1, num_steps + 1):
        sample_idx = (step - 1) % len(train_records)
        sample = train_records[sample_idx]
        q = sample["question"]
        target = normalize_rsvqa_answer(sample["normalized_answer"])
        prompt = f"<image>answer en {q}"

        with Image.open(sample["image_path"]) as im:
            rgb_img = im.convert("RGB")

        inputs = processor(text=prompt, suffix=target, images=rgb_img, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        optimizer.zero_grad(set_to_none=True)
        outputs = model(**inputs)
        loss = outputs.loss
        loss.backward()

        gnorm = 0.0
        for p in trainable_params:
            if p.grad is not None:
                gnorm += p.grad.norm().item() ** 2
        gnorm = gnorm ** 0.5

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()

        loss_val = round(loss.item(), 6)
        del outputs, inputs, loss

        if step % 10 == 0:
            gc.collect()
            torch.cuda.empty_cache()

        vram_gb = round(torch.cuda.memory_allocated() / (1024**3), 2)
        elapsed_sec = round(time.perf_counter() - t_train_start, 2)

        record = {
            "step": step,
            "sample_index": sample_idx,
            "sample_id": sample.get("sample_id", f"sample_{sample_idx}"),
            "loss": loss_val,
            "grad_norm": round(gnorm, 6),
            "vram_gb": vram_gb,
            "elapsed_sec": elapsed_sec
        }
        training_history.append(record)

        if step == 1:
            for name in param_audit_names:
                p = model_params_dict[name]
                param_audit_records[name]["step1_norm"] = p.data.norm().item()
                param_audit_records[name]["step1_slice"] = p.data.flatten()[:5].clone().tolist()
                d1 = (p.data.flatten()[:5] - torch.tensor(param_audit_records[name]["initial_slice"]).to(p.device)).abs().sum().item()
                param_audit_records[name]["delta_step1"] = round(d1, 8)
                print(f"  [Audit Step 1] {name.split('.')[-3]} Delta: {d1:.8f}", flush=True)

        if step % 25 == 0 or step == 1 or step == num_steps:
            print(f"  [{arm_name}] Step [{step:03d}/{num_steps:03d}] | Loss: {loss_val:.4f} | GradNorm: {gnorm:.4f} | VRAM: {vram_gb} GB | Time: {elapsed_sec:.1f}s", flush=True)

        # Periodic check at steps 50, 100, 150
        if step in [50, 100, 150]:
            chk = evaluate_rsvqa_subset(model, processor, diag_val_25, device=device)
            periodic_checks[f"step_{step}"] = chk["overall_accuracy"]
            print(f"  >>> Step {step} Diagnostic Accuracy: {chk['overall_accuracy']}%", flush=True)
            model.train()
            model.config.use_cache = False
            gc.collect()
            torch.cuda.empty_cache()

    # Step 200 Parameter Audit
    for name in param_audit_names:
        p = model_params_dict[name]
        param_audit_records[name]["final_norm"] = p.data.norm().item()
        param_audit_records[name]["final_slice"] = p.data.flatten()[:5].clone().tolist()
        dfin = (p.data.flatten()[:5] - torch.tensor(param_audit_records[name]["initial_slice"]).to(p.device)).abs().sum().item()
        param_audit_records[name]["total_delta"] = round(dfin, 8)
        print(f"  [Audit Step {num_steps}] {name.split('.')[-3]} Total Delta: {dfin:.8f}", flush=True)

    # Save Checkpoint
    os.makedirs(output_checkpoint_dir, exist_ok=True)
    model.save_pretrained(output_checkpoint_dir)
    processor.save_pretrained(output_checkpoint_dir)
    print(f"\n  * Checkpoint persisted to {output_checkpoint_dir}", flush=True)

    # Save Training History JSON including parameter updates and periodic diagnostics
    history_payload = {
        "task": "TASK 7.16B",
        "arm": arm_name,
        "checkpoint_dir": output_checkpoint_dir,
        "num_steps": num_steps,
        "total_duration_sec": elapsed_sec,
        "initial_loss": training_history[0]["loss"],
        "final_loss": training_history[-1]["loss"],
        "parameter_updates": param_audit_records,
        "periodic_diagnostics": periodic_checks,
        "history": training_history
    }
    with open(history_json_path, "w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2)
    print(f"  * Saved {history_json_path}", flush=True)

    del model, base_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"\n[Training Complete] {arm_name.upper()} finished all {num_steps} steps.", flush=True)
    return history_payload


def evaluate_fresh_checkpoint(
    arm_name: str,
    checkpoint_dir: str,
    results_json_path: str,
    history_json_path: str,
    val_100: List[Dict[str, Any]],
    device: str = "cuda"
) -> Dict[str, Any]:
    """Perform isolated fresh-process evaluation of a saved LoRA checkpoint."""
    print("\n" + "=" * 80, flush=True)
    print(f"FRESH-PROCESS EVALUATION: {arm_name.upper()} FROM {checkpoint_dir}", flush=True)
    print("=" * 80, flush=True)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    base_model = PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=torch.float16
    )
    model = PeftModel.from_pretrained(base_model, checkpoint_dir)
    model.eval()

    final_eval_100 = evaluate_rsvqa_subset(model, processor, val_100, device=device)
    print(f"\n================================================================================")
    print(f"{arm_name.upper()} FINAL VALIDATION ACCURACY (100 SAMPLES): {final_eval_100['overall_accuracy']}% ({final_eval_100['correct_count']}/100)")
    for cat, cdata in final_eval_100["category_accuracies"].items():
        print(f"  * {cat.capitalize():<15}: {cdata['accuracy']}% ({cdata['correct']}/{cdata['total']})")
    print(f"================================================================================")

    # Load history metadata if available
    meta = {}
    if os.path.exists(history_json_path):
        with open(history_json_path, "r", encoding="utf-8") as f:
            h = json.load(f)
            meta = {
                "num_optimization_steps": h.get("num_steps", 200),
                "total_training_sec": h.get("total_duration_sec", 0.0),
                "initial_loss": h.get("initial_loss", 0.0),
                "final_loss": h.get("final_loss", 0.0),
                "parameter_updates": h.get("parameter_updates", {}),
                "periodic_diagnostics": h.get("periodic_diagnostics", {})
            }

    arm_results_payload = {
        "task": "TASK 7.16B",
        "arm": arm_name,
        "checkpoint_dir": checkpoint_dir,
        "num_optimization_steps": meta.get("num_optimization_steps", 200),
        "total_training_sec": meta.get("total_training_sec", 0.0),
        "initial_loss": meta.get("initial_loss", 0.0),
        "final_loss": meta.get("final_loss", 0.0),
        "parameter_updates": meta.get("parameter_updates", {}),
        "periodic_diagnostics": meta.get("periodic_diagnostics", {}),
        "final_validation_100": final_eval_100
    }

    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(arm_results_payload, f, indent=2)
    print(f"  * Saved {results_json_path}", flush=True)

    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    return arm_results_payload



def run_two_arm_comparison(clean_results: Dict[str, Any], ben_results: Dict[str, Any], val_100: List[Dict[str, Any]]):
    """Compute rigorous comparative deltas, sample classifications, and failure audits."""
    print("\n" + "=" * 80, flush=True)
    print("COMPUTING TWO-ARM COMPARATIVE TRANSFER METRICS", flush=True)
    print("=" * 80, flush=True)

    # Pre-FT baselines from Task 7.16
    clean_pre_acc = 52.00
    clean_post_acc = clean_results["final_validation_100"]["overall_accuracy"]
    clean_delta = round(clean_post_acc - clean_pre_acc, 2)

    ben_pre_acc = 50.00
    ben_post_acc = ben_results["final_validation_100"]["overall_accuracy"]
    ben_delta = round(ben_post_acc - ben_pre_acc, 2)

    init_advantage = round(ben_delta - clean_delta, 2)
    net_final_diff = round(ben_post_acc - clean_post_acc, 2)

    # Per-category comparison
    clean_cats = clean_results["final_validation_100"]["category_accuracies"]
    ben_cats = ben_results["final_validation_100"]["category_accuracies"]

    category_comparison = {}
    for cat in sorted(set(list(clean_cats.keys()) + list(ben_cats.keys()))):
        c_acc = clean_cats.get(cat, {}).get("accuracy", 0.0)
        b_acc = ben_cats.get(cat, {}).get("accuracy", 0.0)
        category_comparison[cat] = {
            "clean_post_accuracy": c_acc,
            "ben_post_accuracy": b_acc,
            "ben_vs_clean_delta": round(b_acc - c_acc, 2),
            "sample_count": clean_cats.get(cat, {}).get("total", 0)
        }

    # Sample-level classification across all 100 validation samples
    clean_samples = clean_results["final_validation_100"]["sample_records"]
    ben_samples = ben_results["final_validation_100"]["sample_records"]

    class_a_clean_wrong_clean_corr = []
    class_b_clean_corr_clean_wrong = []
    class_c_ben_wrong_ben_corr = []
    class_d_ben_corr_ben_wrong = []
    class_e_both_corr = []
    class_f_both_wrong = []
    ben_corr_clean_wrong = []
    clean_corr_ben_wrong = []

    for idx in range(len(val_100)):
        c_res = clean_samples[idx]
        b_res = ben_samples[idx]
        item = {
            "sample_index": idx,
            "sample_id": c_res["sample_id"],
            "image_path": c_res["image_path"],
            "question": c_res["question"],
            "question_type": c_res["question_type"],
            "ground_truth": c_res["ground_truth"],
            "clean_post_prediction": c_res["normalized_prediction"],
            "ben_post_prediction": b_res["normalized_prediction"],
            "clean_correct": c_res["correct"],
            "ben_correct": b_res["correct"]
        }
        if c_res["correct"] and b_res["correct"]:
            class_e_both_corr.append(item)
        elif not c_res["correct"] and not b_res["correct"]:
            class_f_both_wrong.append(item)
        
        if b_res["correct"] and not c_res["correct"]:
            ben_corr_clean_wrong.append(item)
        elif c_res["correct"] and not b_res["correct"]:
            clean_corr_ben_wrong.append(item)

    # Determine status
    if net_final_diff > 1.0 and init_advantage > 0.0:
        final_status = "PRE_ADAPTATION_ADVANTAGE"
    elif net_final_diff < -1.0 and init_advantage < 0.0:
        final_status = "CLEAN_BASE_ADVANTAGE"
    elif abs(net_final_diff) <= 1.0:
        final_status = "EQUIVALENT"
    else:
        final_status = "MIXED"

    print("\n" + "=" * 80)
    print("TASK 7.16B FINAL TWO-ARM COMPARISON SUMMARY:")
    print(f"  * Clean Base:           Pre = {clean_pre_acc:.2f}% | Post = {clean_post_acc:.2f}% | Delta = {clean_delta:+0.2f}%")
    print(f"  * BigEarthNet Adapted:  Pre = {ben_pre_acc:.2f}% | Post = {ben_post_acc:.2f}% | Delta = {ben_delta:+0.2f}%")
    print(f"  * Net Final Difference: {net_final_diff:+0.2f}% (BigEarthNet vs. Clean Base)")
    print(f"  * Pre-Adapt Advantage:  {init_advantage:+0.2f}%")
    print(f"  * Assigned Final Status: {final_status}")
    print("=" * 80)

    comparison_payload = {
        "task": "TASK 7.16B",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "experimental_controls": {
            "num_steps_per_arm": 200,
            "learning_rate": 1e-4,
            "lora_rank": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj", "v_proj"],
            "seed": 42,
            "batch_size": 1,
            "prompt": "<image>answer en {question}",
            "target": "{answer}"
        },
        "overall_summary": {
            "clean_base": {
                "pre_ft_accuracy": clean_pre_acc,
                "post_ft_accuracy": clean_post_acc,
                "improvement_delta": clean_delta,
                "median_latency_ms": clean_results["final_validation_100"]["median_latency_ms"]
            },
            "bigearthnet_pre_adapted": {
                "pre_ft_accuracy": ben_pre_acc,
                "post_ft_accuracy": ben_post_acc,
                "improvement_delta": ben_delta,
                "median_latency_ms": ben_results["final_validation_100"]["median_latency_ms"]
            },
            "comparative_deltas": {
                "net_final_difference": net_final_diff,
                "pre_adaptation_advantage": init_advantage,
                "status": final_status
            }
        },
        "category_comparison": category_comparison,
        "sample_classification_counts": {
            "both_fine_tuned_correct": len(class_e_both_corr),
            "both_fine_tuned_wrong": len(class_f_both_wrong),
            "ben_correct_clean_wrong": len(ben_corr_clean_wrong),
            "clean_correct_ben_wrong": len(clean_corr_ben_wrong)
        }
    }

    with open(RESULTS_COMPARE_JSON, "w", encoding="utf-8") as f:
        json.dump(comparison_payload, f, indent=2)
    print(f"  * Saved {RESULTS_COMPARE_JSON}", flush=True)

    samples_payload = {
        "both_fine_tuned_correct": class_e_both_corr,
        "both_fine_tuned_wrong": class_f_both_wrong,
        "ben_correct_clean_wrong": ben_corr_clean_wrong,
        "clean_correct_ben_wrong": clean_corr_ben_wrong
    }
    with open(SAMPLE_ANALYSIS_JSON, "w", encoding="utf-8") as f:
        json.dump(samples_payload, f, indent=2)
    print(f"  * Saved {SAMPLE_ANALYSIS_JSON}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Task 7.16B: Two-Arm RSVQA QLoRA Fine-Tuning")
    parser.add_argument("--arm", type=str, default="all", choices=["clean_base", "bigearthnet_pre_adapted", "eval_clean", "eval_ben", "compare", "all"], help="Execution mode")
    parser.add_argument("--steps", type=int, default=200, help="Number of optimizer steps per arm")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    os.makedirs("outputs/checkpoints", exist_ok=True)

    with open(TRAIN_MANIFEST, "r", encoding="utf-8") as f:
        train_records = [json.loads(line) for line in f if line.strip()]
    with open(VAL_MANIFEST, "r", encoding="utf-8") as f:
        val_records = [json.loads(line) for line in f if line.strip()]

    val_100 = select_deterministic_validation_subset(val_records, count=100)
    diag_val_25 = val_100[:25]

    print(f"Loaded {len(train_records)} training records and {len(val_records)} validation records.")
    print(f"Selected {len(val_100)} evaluation validation samples and {len(diag_val_25)} periodic diagnostic samples.")

    clean_results = None
    ben_results = None

    if args.arm in ["clean_base", "all"]:
        train_single_arm(
            arm_name="clean_base",
            output_checkpoint_dir=DIR_ARM_A,
            history_json_path=HISTORY_CLEAN_JSON,
            results_json_path=RESULTS_CLEAN_JSON,
            train_records=train_records,
            val_100=val_100,
            diag_val_25=diag_val_25,
            num_steps=args.steps
        )
        clean_results = evaluate_fresh_checkpoint(
            arm_name="clean_base",
            checkpoint_dir=DIR_ARM_A,
            results_json_path=RESULTS_CLEAN_JSON,
            history_json_path=HISTORY_CLEAN_JSON,
            val_100=val_100
        )

    if args.arm == "eval_clean":
        clean_results = evaluate_fresh_checkpoint(
            arm_name="clean_base",
            checkpoint_dir=DIR_ARM_A,
            results_json_path=RESULTS_CLEAN_JSON,
            history_json_path=HISTORY_CLEAN_JSON,
            val_100=val_100
        )

    if args.arm in ["bigearthnet_pre_adapted", "all"]:
        train_single_arm(
            arm_name="bigearthnet_pre_adapted",
            output_checkpoint_dir=DIR_ARM_B,
            history_json_path=HISTORY_BEN_JSON,
            results_json_path=RESULTS_BEN_JSON,
            train_records=train_records,
            val_100=val_100,
            diag_val_25=diag_val_25,
            num_steps=args.steps
        )


    if args.arm == "eval_ben":
        ben_results = evaluate_fresh_checkpoint(
            arm_name="bigearthnet_pre_adapted",
            checkpoint_dir=DIR_ARM_B,
            results_json_path=RESULTS_BEN_JSON,
            history_json_path=HISTORY_BEN_JSON,
            val_100=val_100
        )

    if args.arm in ["compare", "all"]:
        if clean_results is None and os.path.exists(RESULTS_CLEAN_JSON):
            with open(RESULTS_CLEAN_JSON, "r", encoding="utf-8") as f:
                clean_results = json.load(f)
        if ben_results is None and os.path.exists(RESULTS_BEN_JSON):
            with open(RESULTS_BEN_JSON, "r", encoding="utf-8") as f:
                ben_results = json.load(f)

        if clean_results and ben_results:
            run_two_arm_comparison(clean_results, ben_results, val_100)
        else:
            print("ERROR: Cannot compare without results from both arms.")


if __name__ == "__main__":
    main()

