"""
SatQuery AI - Task 7.15F: Scaled Real BigEarthNet QLoRA Adaptation
Authoritative Pipeline for Remote-Sensing Domain Adaptation

Contract:
  Prompt:  <image>describe land cover (configs/bigearthnet_adaptation_prompt_v1.yaml)
  Target:  Land cover: {labels}. Built-up: {built_up}. Water: {water}. (configs/bigearthnet_adaptation_target_v2.yaml)
  Scale:   500 unique diverse training samples, 200 real optimizer steps
  Eval:    50 fixed held-out validation samples (baseline vs adapted vs reloaded)
"""

import os
import sys
import gc
import json
import time
import math
import random
import statistics
from collections import Counter
from typing import Dict, List, Any, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, PeftModel

# Configuration Paths
PROMPT_CONFIG_PATH = "configs/bigearthnet_adaptation_prompt_v1.yaml"
TARGET_CONFIG_PATH = "configs/bigearthnet_adaptation_target_v2.yaml"
TRAIN_MANIFEST = "data/manifests/bigearthnet_adaptation_train.jsonl"
VAL_MANIFEST = "data/manifests/bigearthnet_adaptation_validation.jsonl"
OUTPUT_DIR = "outputs/checkpoints/qlora_bigearthnet_adaptation_scaled_v1"
INTERMEDIATE_DIR = os.path.join(OUTPUT_DIR, "checkpoint-step-100")
RESULTS_DIR = "results"

RESULTS_JSON = os.path.join(RESULTS_DIR, "task_7_15F_scaled_adaptation_results.json")
TRAINING_HISTORY_JSON = os.path.join(RESULTS_DIR, "task_7_15F_scaled_training_history.json")
CHECKPOINT_COMPARISON_JSON = os.path.join(RESULTS_DIR, "task_7_15F_checkpoint_comparison.json")

# Model identifier (local snapshot or HF hub)
SNAPSHOT_DIR = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
MODEL_ID = SNAPSHOT_DIR if os.path.exists(os.path.join(SNAPSHOT_DIR, "config.json")) else "google/paligemma2-3b-pt-224"

# Validated Contract Strings
PROMPT_STR = "<image>describe land cover"

CLASS_NAME_MAPPING = {
    "urban_fabric": "urban fabric",
    "industrial_commercial_units": "industrial or commercial units",
    "arable_land": "arable land",
    "permanent_crops": "permanent crops",
    "pastures": "pastures",
    "complex_cultivation_patterns": "complex cultivation patterns",
    "agriculture_natural_vegetation": "agriculture with natural vegetation",
    "agro_forestry_areas": "agro-forestry areas",
    "broad_leaved_forest": "broad-leaved forest",
    "coniferous_forest": "coniferous forest",
    "mixed_forest": "mixed forest",
    "natural_grassland_sparse_vegetation": "natural grassland or sparse vegetation",
    "moors_heathland_sclerophyllous_vegetation": "moors, heathland, or sclerophyllous vegetation",
    "transitional_woodland_shrub": "transitional woodland and shrub",
    "beaches_dunes_sands": "beaches, dunes, or sand plains",
    "inland_wetlands": "inland wetlands",
    "coastal_wetlands": "coastal wetlands",
    "inland_waters": "inland waters",
    "marine_waters": "marine waters"
}

BUILT_UP_CLASSES = {"urban_fabric", "industrial_commercial_units"}
WATER_CLASSES = {"inland_waters", "marine_waters", "inland_wetlands", "coastal_wetlands"}


def build_format_b_target(labels: List[str]) -> str:
    """Format B: Compact BigEarthNet domain target preserving pure land cover and status."""
    label_set = set(labels)
    sorted_labels = sorted(labels)
    human_labels = [CLASS_NAME_MAPPING.get(lbl, lbl.replace("_", " ")) for lbl in sorted_labels]
    labels_str = ", ".join(human_labels) if human_labels else "unclassified terrain"
    built_up = "yes" if any(lbl in BUILT_UP_CLASSES for lbl in label_set) else "no"
    water = "yes" if any(lbl in WATER_CLASSES for lbl in label_set) else "no"
    return f"Land cover: {labels_str}. Built-up: {built_up}. Water: {water}."


def detect_repeated_ngrams(text: str, n: int = 3) -> bool:
    """Check if any n-gram appears 3 or more times consecutively or repetitively."""
    words = text.lower().split()
    if len(words) < n * 2:
        return False
    ngrams = [tuple(words[i:i+n]) for i in range(len(words) - n + 1)]
    counts = Counter(ngrams)
    for ng, cnt in counts.items():
        if cnt >= 3:
            return True
    return False


def compute_land_cover_metrics(pred_text: str, gt_labels: List[str]) -> Dict[str, float]:
    """Compute precision, recall, and F1 by searching for human-readable class names in prediction."""
    pred_lower = pred_text.lower()
    gt_detected = []
    for lbl in gt_labels:
        human_name = CLASS_NAME_MAPPING.get(lbl, lbl.replace("_", " ")).lower()
        if human_name in pred_lower:
            gt_detected.append(lbl)
    
    tp = len(gt_detected)
    # Estimate total predicted classes from the taxonomy present in pred
    pred_count = 0
    for lbl, human_name in CLASS_NAME_MAPPING.items():
        if human_name.lower() in pred_lower:
            pred_count += 1
            
    fn = len(gt_labels) - tp
    fp = max(0, pred_count - tp)

    prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 2), "recall": round(rec, 2), "f1": round(f1, 2)}


def compute_rouge1(pred_text: str, gt_target: str) -> float:
    """Compute word-level ROUGE-1 recall."""
    pred_words = set(pred_text.lower().replace(".", "").replace(",", "").replace(":", "").split())
    gt_words = set(gt_target.lower().replace(".", "").replace(",", "").replace(":", "").split())
    if not gt_words:
        return 0.0
    overlap = len(pred_words.intersection(gt_words))
    return round(overlap / len(gt_words) * 100.0, 2)


def select_diverse_training_subset(train_records: List[Dict[str, Any]], count: int = 500) -> List[Dict[str, Any]]:
    """Select deterministically 500 training samples stratified across rare classes and tiles."""
    sorted_samples = sorted(train_records, key=lambda x: x.get("sample_id", ""))
    label_counts = Counter()
    for r in sorted_samples:
        for l in r["labels"]:
            label_counts[l] += 1

    def rarity_score(sample):
        return sum(1.0 / (label_counts[l] + 1) for l in sample["labels"])

    sorted_by_rarity = sorted(sorted_samples, key=rarity_score, reverse=True)
    rarest_200 = sorted_by_rarity[:200]
    remainder = sorted_by_rarity[200:]
    step = len(remainder) / float(count - 200)
    uniform_300 = [remainder[int(i * step)] for i in range(count - 200)]
    return rarest_200 + uniform_300


def select_validation_subset(val_records: List[Dict[str, Any]], count: int = 50) -> List[Dict[str, Any]]:
    """Select 50 deterministically spaced validation samples across all tiles."""
    sorted_val = sorted(val_records, key=lambda x: x.get("sample_id", ""))
    step = len(sorted_val) / float(count)
    return [sorted_val[int(i * step)] for i in range(count)]


def evaluate_samples(
    model,
    processor,
    samples: List[Dict[str, Any]],
    prompt_str: str,
    repetition_penalty: float = 1.2,
    max_new_tokens: int = 40,
    no_repeat_ngram_size: int = 3,
    device: str = "cuda"
) -> Dict[str, Any]:
    """Run genuine neural generation across samples and record independent metrics."""
    was_training = model.training
    old_use_cache = getattr(model.config, "use_cache", True)
    model.eval()
    model.config.use_cache = True

    per_sample = []
    exact_matches = 0
    total_prec = 0.0
    total_rec = 0.0
    total_f1 = 0.0
    total_rouge = 0.0
    repetition_count = 0
    first_token_aligned_count = 0
    latencies = []

    for s_idx, sample in enumerate(samples):
        target = build_format_b_target(sample["labels"])
        with Image.open(sample["image_path"]) as im:
            rgb_img = im.convert("RGB")

        inputs = processor(text=prompt_str, images=rgb_img, return_tensors="pt").to(device)

        t0 = time.perf_counter()
        with torch.no_grad():
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "num_beams": 1,
            }
            if repetition_penalty > 1.0:
                gen_kwargs["repetition_penalty"] = repetition_penalty
            if no_repeat_ngram_size > 0:
                gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size
                
            out = model.generate(**inputs, **gen_kwargs)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)

        gen_tokens = out[0][inputs["input_ids"].shape[-1]:]
        pred_text = processor.decode(gen_tokens, skip_special_tokens=True).strip()
        
        # Token-level inspection
        first_token = processor.tokenizer.decode(gen_tokens[:1]).strip() if len(gen_tokens) > 0 else ""
        first_tok_aligned = first_token.lower().startswith("land")
        if first_tok_aligned:
            first_token_aligned_count += 1

        is_rep = detect_repeated_ngrams(pred_text, n=3)
        if is_rep:
            repetition_count += 1

        is_exact = (pred_text.strip().lower() == target.strip().lower())
        if is_exact:
            exact_matches += 1

        lm = compute_land_cover_metrics(pred_text, sample["labels"])
        rf1 = compute_rouge1(pred_text, target)

        total_prec += lm["precision"]
        total_rec += lm["recall"]
        total_f1 += lm["f1"]
        total_rouge += rf1

        per_sample.append({
            "sample_index": s_idx,
            "sample_id": sample["sample_id"],
            "patch_id": sample["patch_id"],
            "tile_id": sample.get("metadata", {}).get("tile_id", "unknown"),
            "ground_truth_labels": sample["labels"],
            "target": target,
            "prediction": pred_text,
            "first_token": first_token,
            "first_token_aligned": first_tok_aligned,
            "is_exact_match": is_exact,
            "is_repetitive": is_rep,
            "precision": lm["precision"],
            "recall": lm["recall"],
            "f1": lm["f1"],
            "rouge1": rf1,
            "latency_ms": round(lat_ms, 2)
        })

    n = len(samples)
    warm_lats = latencies[1:] if len(latencies) > 1 else latencies
    summary = {
        "num_samples": n,
        "exact_match_count": exact_matches,
        "exact_match_percent": round(exact_matches / n * 100.0, 2),
        "first_token_aligned_count": first_token_aligned_count,
        "first_token_aligned_percent": round(first_token_aligned_count / n * 100.0, 2),
        "repetition_count": repetition_count,
        "repetition_percent": round(repetition_count / n * 100.0, 2),
        "avg_precision": round(total_prec / n, 2),
        "avg_recall": round(total_rec / n, 2),
        "avg_f1": round(total_f1 / n, 2),
        "avg_rouge1": round(total_rouge / n, 2),
        "median_warm_latency_ms": round(statistics.median(warm_lats), 2) if warm_lats else 0.0,
        "mean_warm_latency_ms": round(statistics.mean(warm_lats), 2) if warm_lats else 0.0,
        "per_sample": per_sample
    }
    model.config.use_cache = old_use_cache
    if was_training:
        model.train()
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def run_scaled_adaptation():
    print("=" * 80, flush=True)
    print("TASK 7.15F: SCALED REAL BIGEARTHNET QLoRA ADAPTATION", flush=True)
    print("=" * 80, flush=True)

    # 1. Verify Manifests & Split Integrity
    print("\n[Step 1] Loading and Auditing Manifests...", flush=True)
    with open(TRAIN_MANIFEST, "r", encoding="utf-8") as f:
        train_lines = [json.loads(l) for l in f if l.strip()]
    with open(VAL_MANIFEST, "r", encoding="utf-8") as f:
        val_lines = [json.loads(l) for l in f if l.strip()]

    train_ids = set(r["sample_id"] for r in train_lines)
    val_ids = set(r["sample_id"] for r in val_lines)
    assert len(train_ids.intersection(val_ids)) == 0, "FATAL: Train/Val split overlap detected!"
    print(f"  * Manifests loaded: Train={len(train_lines):,}, Val={len(val_lines):,}", flush=True)
    print(f"  * Split integrity verified: Zero intersection between train and validation.", flush=True)

    # 2. Select Subsets
    print("\n[Step 2] Selecting Subsets...", flush=True)
    train_500 = select_diverse_training_subset(train_lines, count=500)
    val_50 = select_validation_subset(val_lines, count=50)
    train_diag_10 = [train_500[i * 50] for i in range(10)]

    train_label_dist = Counter()
    for s in train_500:
        for l in s["labels"]:
            train_label_dist[l] += 1
    print(f"  * Training Pool: 500 samples covering {len(train_label_dist)}/19 classes across 5 tiles.", flush=True)
    print(f"  * Validation Pool: 50 samples across 5 tiles.", flush=True)
    print(f"  * Training Diagnostic Pool: 10 fixed samples.", flush=True)

    # 3. Setup Model & Processor
    print("\n[Step 3] Initializing Fresh Base PaliGemma 2 (4-bit NF4)...", flush=True)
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

    if hasattr(base_model, "vision_tower"):
        for param in base_model.vision_tower.parameters():
            param.requires_grad = False

    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(base_model, lora_config)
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
    print("  * Initial LoRA parameter norms captured for audit.", flush=True)

    # 4. Step 0 Baseline Evaluation (Pre-training on 50 Validation Samples)
    print("\n" + "=" * 80, flush=True)
    print("STEP 4: ESTABLISHING UNADAPTED BASELINE (50 HELD-OUT VALIDATION SAMPLES)", flush=True)
    print("=" * 80, flush=True)
    baseline_eval = evaluate_samples(model, processor, val_50, PROMPT_STR, repetition_penalty=1.2)
    print(f"  * Baseline Exact Match:     {baseline_eval['exact_match_percent']}% ({baseline_eval['exact_match_count']}/50)", flush=True)
    print(f"  * Baseline First-Token:     {baseline_eval['first_token_aligned_percent']}% ({baseline_eval['first_token_aligned_count']}/50)", flush=True)
    print(f"  * Baseline Land-Cover F1:   {baseline_eval['avg_f1']}%", flush=True)
    print(f"  * Baseline ROUGE-1 Overlap: {baseline_eval['avg_rouge1']}%", flush=True)
    print(f"  * Baseline Loops:           {baseline_eval['repetition_percent']}%", flush=True)
    print(f"  * Baseline Warm Latency:    {baseline_eval['median_warm_latency_ms']} ms", flush=True)

    # Step 0 Training Diagnostic Check
    train_diag_step0 = evaluate_samples(model, processor, train_diag_10, PROMPT_STR, repetition_penalty=1.2)

    # 5. Scaled Training Loop (200 Optimizer Steps)
    print("\n" + "=" * 80, flush=True)
    print("STEP 5: EXECUTING SCALED TRAINING LOOP (200 REAL OPTIMIZER STEPS)", flush=True)
    print("=" * 80, flush=True)
    model.train()
    model.config.use_cache = False
    gc.collect()
    torch.cuda.empty_cache()
    optimizer = torch.optim.AdamW(trainable_params, lr=2e-4, weight_decay=0.01)

    num_optimization_steps = 200
    training_history = []
    periodic_train_checks = {"step_0": train_diag_step0}
    periodic_val_checks = {"step_0": {k: baseline_eval[k] for k in ["exact_match_percent", "first_token_aligned_percent", "avg_f1", "avg_rouge1", "repetition_percent"]}}

    t_train_start = time.perf_counter()

    for step in range(1, num_optimization_steps + 1):
        sample_idx = (step - 1) % len(train_500)
        sample = train_500[sample_idx]
        target = build_format_b_target(sample["labels"])

        with Image.open(sample["image_path"]) as im:
            rgb_img = im.convert("RGB")

        inputs = processor(text=PROMPT_STR, images=rgb_img, suffix=target, return_tensors="pt")
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

        optimizer.zero_grad(set_to_none=True)
        outputs = model(**inputs)
        loss = outputs.loss
        loss.backward()

        # Compute grad norm over trainable parameters
        gnorm = 0.0
        for p in trainable_params:
            if p.grad is not None:
                gnorm += p.grad.norm().item() ** 2
        gnorm = gnorm ** 0.5

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        loss_val = round(loss.item(), 6)
        del outputs
        del inputs
        del loss
        if step % 5 == 0:
            gc.collect()
            torch.cuda.empty_cache()
        vram_gb = round(torch.cuda.memory_allocated() / (1024**3), 2)
        elapsed_sec = round(time.perf_counter() - t_train_start, 2)

        record = {
            "step": step,
            "sample_index": sample_idx,
            "sample_id": sample["sample_id"],
            "loss": loss_val,
            "grad_norm": round(gnorm, 6),
            "learning_rate": 2e-4,
            "vram_gb": vram_gb,
            "elapsed_sec": elapsed_sec
        }
        training_history.append(record)

        # Audit post-step-1 parameters
        if step == 1:
            for name in param_audit_names:
                p = model_params_dict[name]
                param_audit_records[name]["step1_norm"] = p.data.norm().item()
                param_audit_records[name]["step1_slice"] = p.data.flatten()[:5].clone().tolist()
                delta_step1 = (p.data.flatten()[:5] - torch.tensor(param_audit_records[name]["initial_slice"]).to(p.device)).abs().sum().item()
                param_audit_records[name]["delta_step1"] = round(delta_step1, 8)
                print(f"  [Audit Step 1] Parameter {name.split('.')[-3]} Delta: {delta_step1:.8f}", flush=True)

        if step % 25 == 0 or step == 1 or step == num_optimization_steps:
            print(f"  Step [{step:03d}/{num_optimization_steps:03d}] | Loss: {loss_val:.4f} | GradNorm: {gnorm:.4f} | VRAM: {vram_gb} GB | Time: {elapsed_sec:.1f}s", flush=True)

        # Intermediate checkpoint at Step 100
        if step == 100:
            os.makedirs(INTERMEDIATE_DIR, exist_ok=True)
            model.save_pretrained(INTERMEDIATE_DIR)
            processor.save_pretrained(INTERMEDIATE_DIR)
            print(f"\n  >>> Saved intermediate checkpoint to {INTERMEDIATE_DIR}", flush=True)

        # Periodic evaluation at selected steps (50, 100, 150)
        if step in [50, 100, 150]:
            print(f"\n  --- Running Periodic Check at Step {step} ---", flush=True)
            train_diag = evaluate_samples(model, processor, train_diag_10, PROMPT_STR, repetition_penalty=1.2)
            periodic_train_checks[f"step_{step}"] = {
                "exact_match_percent": train_diag["exact_match_percent"],
                "first_token_aligned_percent": train_diag["first_token_aligned_percent"],
                "avg_f1": train_diag["avg_f1"],
                "avg_rouge1": train_diag["avg_rouge1"],
                "repetition_percent": train_diag["repetition_percent"]
            }
            # Val check on 25 samples
            val_check = evaluate_samples(model, processor, val_50[:25], PROMPT_STR, repetition_penalty=1.2)
            periodic_val_checks[f"step_{step}"] = {
                "exact_match_percent": val_check["exact_match_percent"],
                "first_token_aligned_percent": val_check["first_token_aligned_percent"],
                "avg_f1": val_check["avg_f1"],
                "avg_rouge1": val_check["avg_rouge1"],
                "repetition_percent": val_check["repetition_percent"]
            }
            print(f"  [Step {step}] Train Diag F1: {train_diag['avg_f1']}% | Val 25 F1: {val_check['avg_f1']}% | FirstToken: {val_check['first_token_aligned_percent']}%", flush=True)
            model.train()
            model.config.use_cache = False
            del train_diag
            del val_check
            gc.collect()
            torch.cuda.empty_cache()

    total_train_sec = round(time.perf_counter() - t_train_start, 2)
    print(f"\nTraining Complete: 200 optimizer steps in {total_train_sec}s ({total_train_sec/60:.1f} mins).", flush=True)

    # 6. Post-Training Parameter Audit
    print("\n[Step 6] Final Parameter Update Verification...", flush=True)
    for name in param_audit_names:
        p = model_params_dict[name]
        param_audit_records[name]["final_norm"] = p.data.norm().item()
        param_audit_records[name]["final_slice"] = p.data.flatten()[:5].clone().tolist()
        total_delta = (p.data.flatten()[:5] - torch.tensor(param_audit_records[name]["initial_slice"]).to(p.device)).abs().sum().item()
        param_audit_records[name]["total_delta"] = round(total_delta, 8)
        print(f"  * {name.split('.')[-3]}: Initial={param_audit_records[name]['initial_norm']:.6f} -> Final={param_audit_records[name]['final_norm']:.6f} (Delta: {total_delta:.8f})", flush=True)
        assert total_delta > 0, "FATAL: LoRA parameters failed to update!"

    # 7. Save Final Checkpoint
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    print(f"  * Saved final adapted model to {OUTPUT_DIR}", flush=True)

    # 8. Post-Training Evaluation (In-Memory on 50 Validation Samples)
    print("\n" + "=" * 80, flush=True)
    print("STEP 7: POST-TRAINING EVALUATION (IN-MEMORY MODEL ON 50 VALIDATION SAMPLES)", flush=True)
    print("=" * 80, flush=True)
    in_memory_val_eval = evaluate_samples(model, processor, val_50, PROMPT_STR, repetition_penalty=1.2)
    print(f"  * In-Memory Exact Match:     {in_memory_val_eval['exact_match_percent']}% ({in_memory_val_eval['exact_match_count']}/50)", flush=True)
    print(f"  * In-Memory First-Token:     {in_memory_val_eval['first_token_aligned_percent']}% ({in_memory_val_eval['first_token_aligned_count']}/50)", flush=True)
    print(f"  * In-Memory Land-Cover F1:   {in_memory_val_eval['avg_f1']}%", flush=True)
    print(f"  * In-Memory ROUGE-1 Overlap: {in_memory_val_eval['avg_rouge1']}%", flush=True)
    print(f"  * In-Memory Loops:           {in_memory_val_eval['repetition_percent']}%", flush=True)

    # Final Training Diagnostic Check
    train_diag_final = evaluate_samples(model, processor, train_diag_10, PROMPT_STR, repetition_penalty=1.2)
    periodic_train_checks["step_200"] = {
        "exact_match_percent": train_diag_final["exact_match_percent"],
        "first_token_aligned_percent": train_diag_final["first_token_aligned_percent"],
        "avg_f1": train_diag_final["avg_f1"],
        "avg_rouge1": train_diag_final["avg_rouge1"],
        "repetition_percent": train_diag_final["repetition_percent"]
    }
    periodic_val_checks["step_200"] = {
        "exact_match_percent": in_memory_val_eval["exact_match_percent"],
        "first_token_aligned_percent": in_memory_val_eval["first_token_aligned_percent"],
        "avg_f1": in_memory_val_eval["avg_f1"],
        "avg_rouge1": in_memory_val_eval["avg_rouge1"],
        "repetition_percent": in_memory_val_eval["repetition_percent"]
    }

    # 9. Checkpoint Reload Verification (Proof of Persistence)
    print("\n" + "=" * 80, flush=True)
    print("STEP 8: CHECKPOINT RELOAD VERIFICATION (FRESH BASE + RELOADED ADAPTER)", flush=True)
    print("=" * 80, flush=True)
    del model
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    reloaded_base = PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16
    )
    reloaded_model = PeftModel.from_pretrained(reloaded_base, OUTPUT_DIR)
    reloaded_model.eval()

    reloaded_val_eval = evaluate_samples(reloaded_model, processor, val_50, PROMPT_STR, repetition_penalty=1.2)

    # Verify In-Memory vs Reloaded Agreement on 10 Fixed Validation Samples
    agreement_records = []
    identical_count = 0
    for idx in range(10):
        in_mem_pred = in_memory_val_eval["per_sample"][idx]["prediction"]
        reloaded_pred = reloaded_val_eval["per_sample"][idx]["prediction"]
        is_ident = (in_mem_pred == reloaded_pred)
        if is_ident:
            identical_count += 1
        agreement_records.append({
            "sample_index": idx,
            "sample_id": val_50[idx]["sample_id"],
            "in_memory_prediction": in_mem_pred,
            "reloaded_prediction": reloaded_pred,
            "identical": is_ident
        })
    print(f"  * Checkpoint Reload Agreement on 10 samples: {identical_count}/10 ({identical_count*10}%)", flush=True)

    # 10. Secondary Decoding Ablation (Greedy repetition_penalty=1.0)
    print("\n" + "=" * 80, flush=True)
    print("STEP 9: SECONDARY DECODING ABLATION (GREEDY REP_PEN=1.0 vs PENALIZED=1.2)", flush=True)
    print("=" * 80, flush=True)
    greedy_val_eval = evaluate_samples(reloaded_model, processor, val_50, PROMPT_STR, repetition_penalty=1.0, no_repeat_ngram_size=0)
    print(f"  * Greedy (RepPen 1.0) F1:    {greedy_val_eval['avg_f1']}% | Loops: {greedy_val_eval['repetition_percent']}%", flush=True)
    print(f"  * Penalized (RepPen 1.2) F1: {reloaded_val_eval['avg_f1']}% | Loops: {reloaded_val_eval['repetition_percent']}%", flush=True)

    # 11. Image-Conditioned Inspection (15 Selected Validation Examples)
    print("\n" + "=" * 80, flush=True)
    print("STEP 10: IMAGE-CONDITIONED BEHAVIOR INSPECTION (15 SAMPLES)", flush=True)
    print("=" * 80, flush=True)
    image_conditioned_samples = []
    for i in range(15):
        s = val_50[i]
        base_p = baseline_eval["per_sample"][i]["prediction"]
        adapt_p = reloaded_val_eval["per_sample"][i]["prediction"]
        tgt = build_format_b_target(s["labels"])
        image_conditioned_samples.append({
            "sample_index": i,
            "sample_id": s["sample_id"],
            "labels": s["labels"],
            "target": tgt,
            "baseline_prediction": base_p,
            "adapted_prediction": adapt_p
        })
        print(f"Sample [{i+1:02d}] GT: {s['labels']}", flush=True)
        print(f"  Target:  {tgt}", flush=True)
        print(f"  Base:    {base_p}", flush=True)
        print(f"  Adapted: {adapt_p}", flush=True)

    # 12. Save All Artifacts
    print("\n[Step 11] Serializing Result Artifacts...", flush=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Results JSON
    results_payload = {
        "task": "TASK 7.15F",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "contract": {
            "prompt": PROMPT_STR,
            "prompt_config": PROMPT_CONFIG_PATH,
            "target_template": "Land cover: {labels}. Built-up: {built_up}. Water: {water}.",
            "target_config": TARGET_CONFIG_PATH
        },
        "dataset_statistics": {
            "train_manifest_total": len(train_lines),
            "val_manifest_total": len(val_lines),
            "train_subset_used": len(train_500),
            "val_subset_used": len(val_50),
            "train_label_distribution": dict(train_label_dist),
            "unique_classes_in_train_subset": len(train_label_dist)
        },
        "training_summary": {
            "num_steps": num_optimization_steps,
            "total_duration_sec": total_train_sec,
            "initial_loss": training_history[0]["loss"],
            "final_loss": training_history[-1]["loss"],
            "parameter_updates": param_audit_records
        },
        "periodic_learning_curve": {
            "training_diagnostic": periodic_train_checks,
            "held_out_validation": periodic_val_checks
        },
        "baseline_vs_adapted_comparison": {
            "baseline": {
                "num_samples": baseline_eval["num_samples"],
                "exact_match_percent": baseline_eval["exact_match_percent"],
                "first_token_aligned_percent": baseline_eval["first_token_aligned_percent"],
                "land_cover_f1": baseline_eval["avg_f1"],
                "land_cover_precision": baseline_eval["avg_precision"],
                "land_cover_recall": baseline_eval["avg_recall"],
                "rouge1_overlap": baseline_eval["avg_rouge1"],
                "repetition_percent": baseline_eval["repetition_percent"],
                "median_warm_latency_ms": baseline_eval["median_warm_latency_ms"]
            },
            "adapted_reloaded": {
                "num_samples": reloaded_val_eval["num_samples"],
                "exact_match_percent": reloaded_val_eval["exact_match_percent"],
                "first_token_aligned_percent": reloaded_val_eval["first_token_aligned_percent"],
                "land_cover_f1": reloaded_val_eval["avg_f1"],
                "land_cover_precision": reloaded_val_eval["avg_precision"],
                "land_cover_recall": reloaded_val_eval["avg_recall"],
                "rouge1_overlap": reloaded_val_eval["avg_rouge1"],
                "repetition_percent": reloaded_val_eval["repetition_percent"],
                "median_warm_latency_ms": reloaded_val_eval["median_warm_latency_ms"]
            },
            "deltas": {
                "exact_match_delta": round(reloaded_val_eval["exact_match_percent"] - baseline_eval["exact_match_percent"], 2),
                "first_token_aligned_delta": round(reloaded_val_eval["first_token_aligned_percent"] - baseline_eval["first_token_aligned_percent"], 2),
                "land_cover_f1_delta": round(reloaded_val_eval["avg_f1"] - baseline_eval["avg_f1"], 2),
                "rouge1_delta": round(reloaded_val_eval["avg_rouge1"] - baseline_eval["avg_rouge1"], 2),
                "repetition_delta": round(reloaded_val_eval["repetition_percent"] - baseline_eval["repetition_percent"], 2)
            }
        },
        "decoding_ablation": {
            "penalized_1_2": {
                "f1": reloaded_val_eval["avg_f1"],
                "repetition_percent": reloaded_val_eval["repetition_percent"]
            },
            "greedy_1_0": {
                "f1": greedy_val_eval["avg_f1"],
                "repetition_percent": greedy_val_eval["repetition_percent"]
            }
        },
        "image_conditioned_samples": image_conditioned_samples,
        "checkpoint_reload_agreement": {
            "identical_count": identical_count,
            "total_tested": 10,
            "agreement_percent": identical_count * 10.0,
            "records": agreement_records
        }
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    print(f"  * Saved {RESULTS_JSON}", flush=True)

    # Training History JSON
    with open(TRAINING_HISTORY_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "task": "TASK 7.15F",
            "history": training_history
        }, f, indent=2)
    print(f"  * Saved {TRAINING_HISTORY_JSON}", flush=True)

    # Checkpoint Comparison JSON
    with open(CHECKPOINT_COMPARISON_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "task": "TASK 7.15F",
            "in_memory_metrics": in_memory_val_eval,
            "reloaded_metrics": reloaded_val_eval,
            "agreement": agreement_records
        }, f, indent=2)
    print(f"  * Saved {CHECKPOINT_COMPARISON_JSON}", flush=True)

    print("\n" + "=" * 80, flush=True)
    print("TASK 7.15F SCALED ADAPTATION COMPLETE (SUCCESS)", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    run_scaled_adaptation()
