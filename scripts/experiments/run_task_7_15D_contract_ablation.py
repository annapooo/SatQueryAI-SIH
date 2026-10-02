"""
SatQuery AI - Task 7.15D: BigEarthNet Target & Generation Contract Correction
Controlled ablation and micro-overfit experiment comparing:
- Format A: Original PDF-Aligned Verbose Target (50+ tokens with country/tile metadata)
- Format B: Compact Domain Target (~24 tokens, preserving pure BigEarthNet land cover)

Executes:
1. Format A vs Format B Length Analysis
2. Prompt investigation (base model first-token priors)
3. Base Model Teacher-Forced Sanity Test (Format A vs Format B)
4. Base Model Free-Generation Baseline Test (10 samples)
5. Micro-Training Experiment on Format B (20 steps with real QLoRA)
6. Post-Training Evaluation (Teacher-Forced vs Free-Generation on training samples)
7. Repetition Analysis & Decoding Ablation (Greedy vs Repetition Penalty 1.2)
8. Image-Conditioned Visual Sensitivity Verification
9. Held-Out Validation Check (5 held-out samples, no tuning on validation)
10. Exports results to JSON artifacts
"""

import os
import sys
import gc
import json
import time
import re
from typing import Dict, Any, List, Tuple
from collections import Counter
from PIL import Image

import torch
import torch.nn.functional as F
import transformers.modeling_utils as mu
mu.caching_allocator_warmup = lambda *args, **kwargs: None

from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, PeftModel

sys.path.insert(0, os.path.abspath("."))

from scripts.training.run_bigearthnet_adaptation_experiment import (
    calculate_label_metrics,
    compute_token_f1,
    MODEL_ID
)

TRAIN_MANIFEST = "data/manifests/bigearthnet_adaptation_train.jsonl"
VAL_MANIFEST = "data/manifests/bigearthnet_adaptation_validation.jsonl"
MICRO_CHECKPOINT_DIR = "outputs/checkpoints/qlora_bigearthnet_contract_micro_v1"
ABLATION_JSON_FILE = "results/task_7_15D_target_contract_ablation.json"
MICRO_RESULTS_JSON_FILE = "results/task_7_15D_micro_overfit_results.json"

CLASS_NAME_MAPPING = {
    "urban_fabric": "urban fabric",
    "industrial_commercial_units": "industrial or commercial units",
    "arable_land": "arable land",
    "permanent_crops": "permanent crops",
    "pastures": "pastures",
    "complex_cultivation_patterns": "complex cultivation patterns",
    "agriculture_with_natural_vegetation": "agriculture with natural vegetation",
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


def run_contract_ablation():
    print("=" * 80, flush=True)
    print("TASK 7.15D: BIGEARTHNET TARGET & GENERATION CONTRACT CORRECTION", flush=True)
    print("=" * 80, flush=True)

    # 1. Select the 10 diverse training samples across 5 tiles
    with open(TRAIN_MANIFEST, "r", encoding="utf-8") as f:
        all_train_samples = [json.loads(line) for line in f if line.strip()]

    from scratch.select_10_samples import selected as train_10_samples
    print(f"Selected {len(train_10_samples)} training samples across {len(set(s['metadata'].get('tile_id') for s in train_10_samples))} tiles.", flush=True)

    # 2. Select 5 held-out validation samples
    with open(VAL_MANIFEST, "r", encoding="utf-8") as f:
        all_val_samples = [json.loads(line) for line in f if line.strip()]
    val_indices = [0, 50, 100, 200, 400]
    held_out_val_samples = [all_val_samples[i] for i in val_indices]
    print(f"Selected {len(held_out_val_samples)} held-out validation samples.", flush=True)

    # 3. Setup Model & Processor
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    base_model = PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=quant_config,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    base_model.eval()

    # 4. Target Length Statistics
    format_a_lengths = []
    format_b_lengths = []
    sample_records = []

    for idx, s in enumerate(train_10_samples):
        target_a = s["caption"]
        target_b = build_format_b_target(s["labels"])
        tok_len_a = len(processor.tokenizer.encode(target_a, add_special_tokens=False))
        tok_len_b = len(processor.tokenizer.encode(target_b, add_special_tokens=False))
        format_a_lengths.append(tok_len_a)
        format_b_lengths.append(tok_len_b)
        sample_records.append({
            "sample_id": s["sample_id"],
            "tile": s["metadata"].get("tile_id"),
            "country": s["metadata"].get("country"),
            "labels": s["labels"],
            "target_a": target_a,
            "target_b": target_b,
            "len_a_tokens": tok_len_a,
            "len_b_tokens": tok_len_b,
            "image_path": s["image_path"]
        })

    avg_len_a = round(sum(format_a_lengths) / len(format_a_lengths), 1)
    avg_len_b = round(sum(format_b_lengths) / len(format_b_lengths), 1)
    print(f"\n--- Target Length Statistics ---", flush=True)
    print(f"Format A: Min={min(format_a_lengths)}, Avg={avg_len_a}, Max={max(format_a_lengths)} tokens", flush=True)
    print(f"Format B: Min={min(format_b_lengths)}, Avg={avg_len_b}, Max={max(format_b_lengths)} tokens", flush=True)
    print(f"Average token reduction: {round((avg_len_a - avg_len_b)/avg_len_a * 100, 1)}%", flush=True)

    # 5. Base Model Teacher-Forced Sanity Test (Format A vs Format B)
    print("\n--- Base Model Teacher-Forced Sanity Test ---", flush=True)
    base_tf_results = {"format_a": [], "format_b": []}

    for idx, r in enumerate(sample_records):
        with Image.open(r["image_path"]) as im:
            rgb_img = im.convert("RGB")
        
        # Format A
        inp_a = processor(text="<image>caption en", images=rgb_img, suffix=r["target_a"], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_a = base_model(input_ids=inp_a["input_ids"], pixel_values=inp_a["pixel_values"])
        shift_logits_a = out_a.logits[:, :-1, :]
        shift_labels_a = inp_a["labels"][:, 1:]
        mask_a = (shift_labels_a != -100)
        loss_a = F.cross_entropy(shift_logits_a[mask_a].float(), shift_labels_a[mask_a]).item()
        preds_a = shift_logits_a[mask_a].argmax(dim=-1)
        acc_a = (preds_a == shift_labels_a[mask_a]).float().mean().item() * 100.0

        # Format B
        inp_b = processor(text="<image>caption en", images=rgb_img, suffix=r["target_b"], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_b = base_model(input_ids=inp_b["input_ids"], pixel_values=inp_b["pixel_values"])
        shift_logits_b = out_b.logits[:, :-1, :]
        shift_labels_b = inp_b["labels"][:, 1:]
        mask_b = (shift_labels_b != -100)
        loss_b = F.cross_entropy(shift_logits_b[mask_b].float(), shift_labels_b[mask_b]).item()
        preds_b = shift_logits_b[mask_b].argmax(dim=-1)
        acc_b = (preds_b == shift_labels_b[mask_b]).float().mean().item() * 100.0

        base_tf_results["format_a"].append({"sample_index": idx, "loss": round(loss_a, 4), "accuracy": round(acc_a, 2), "tokens": int(mask_a.sum().item())})
        base_tf_results["format_b"].append({"sample_index": idx, "loss": round(loss_b, 4), "accuracy": round(acc_b, 2), "tokens": int(mask_b.sum().item())})
        print(f"Sample [{idx+1:02d}] Format A: Loss={loss_a:.4f}, Acc={acc_a:.1f}% | Format B: Loss={loss_b:.4f}, Acc={acc_b:.1f}%", flush=True)

    avg_base_tf_loss_a = round(sum(x["loss"] for x in base_tf_results["format_a"]) / len(sample_records), 4)
    avg_base_tf_acc_a = round(sum(x["accuracy"] for x in base_tf_results["format_a"]) / len(sample_records), 2)
    avg_base_tf_loss_b = round(sum(x["loss"] for x in base_tf_results["format_b"]) / len(sample_records), 4)
    avg_base_tf_acc_b = round(sum(x["accuracy"] for x in base_tf_results["format_b"]) / len(sample_records), 2)
    print(f"Base Model Average TF: Format A (Loss={avg_base_tf_loss_a}, Acc={avg_base_tf_acc_a}%) vs Format B (Loss={avg_base_tf_loss_b}, Acc={avg_base_tf_acc_b}%)", flush=True)

    # 6. Base Model Free-Generation Baseline Test
    print("\n--- Base Model Free-Generation Baseline Test ---", flush=True)
    base_free_gens = []
    for idx, r in enumerate(sample_records):
        with Image.open(r["image_path"]) as im:
            rgb_img = im.convert("RGB")
        inp = processor(text="<image>caption en", images=rgb_img, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = base_model.generate(**inp, max_new_tokens=40, do_sample=False)
        gen = processor.decode(out[0][inp["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        first_token = processor.tokenizer.decode(out[0][inp["input_ids"].shape[-1]:inp["input_ids"].shape[-1]+1]).strip()
        has_loop = detect_repeated_ngrams(gen, n=3)
        base_free_gens.append({
            "sample_index": idx,
            "sample_id": r["sample_id"],
            "generated_text": gen,
            "first_token": first_token,
            "is_repetitive": has_loop,
            "token_length": len(out[0]) - inp["input_ids"].shape[-1]
        })
        print(f"Sample [{idx+1:02d}] FirstToken: '{first_token}' | Output: '{gen}'", flush=True)

    # 7. Micro-Training Experiment on Format B
    print("\n" + "=" * 80, flush=True)
    print("STEP 3: MICRO-TRAINING EXPERIMENT ON FORMAT B (REAL QLORA)", flush=True)
    print("=" * 80, flush=True)

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    # Wrap base model in fresh LoRA
    adapted_model = get_peft_model(base_model, lora_config)
    adapted_model.train()

    trainable_params = sum(p.numel() for p in adapted_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in adapted_model.parameters())
    print(f"Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.4f}% of {total_params:,})", flush=True)

    optimizer = torch.optim.AdamW(adapted_model.parameters(), lr=2e-4, weight_decay=0.01)

    micro_training_history = []
    start_time = time.time()
    steps_total = 20

    print(f"Beginning {steps_total} micro-optimization steps on 10 samples (Format B)...", flush=True)
    for step in range(steps_total):
        s_idx = step % len(sample_records)
        sample = sample_records[s_idx]
        with Image.open(sample["image_path"]) as im:
            rgb_img = im.convert("RGB")

        inputs = processor(text="<image>caption en", images=rgb_img, suffix=sample["target_b"], return_tensors="pt")
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

        optimizer.zero_grad()
        outputs = adapted_model(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            attention_mask=inputs.get("attention_mask", None)
        )

        shift_logits = outputs.logits[:, :-1, :]
        shift_labels = inputs["labels"][:, 1:]
        mask = (shift_labels != -100)
        loss = F.cross_entropy(shift_logits[mask].float(), shift_labels[mask])

        loss.backward()

        # Compute gradient norm across trainable params
        grad_norm = 0.0
        for p in adapted_model.parameters():
            if p.requires_grad and p.grad is not None:
                grad_norm += p.grad.data.norm(2).item() ** 2
        grad_norm = grad_norm ** 0.5

        optimizer.step()

        loss_val = round(loss.item(), 6)
        micro_training_history.append({
            "step": step + 1,
            "sample_index": s_idx,
            "sample_id": sample["sample_id"],
            "loss": loss_val,
            "grad_norm": round(grad_norm, 6)
        })

        if (step + 1) % 5 == 0 or step == 0:
            print(f"  [Step {step+1:02d}/{steps_total}] Sample {s_idx+1:02d} | Loss: {loss_val:.6f} | GradNorm: {grad_norm:.6f}", flush=True)

    training_duration = round(time.time() - start_time, 2)
    print(f"Micro-training completed in {training_duration}s. Initial Loss: {micro_training_history[0]['loss']:.4f} -> Final Loss: {micro_training_history[-1]['loss']:.4f}", flush=True)

    # Save Checkpoint
    os.makedirs(MICRO_CHECKPOINT_DIR, exist_ok=True)
    adapted_model.save_pretrained(MICRO_CHECKPOINT_DIR)
    processor.save_pretrained(MICRO_CHECKPOINT_DIR)
    print(f"Saved micro-overfit checkpoint to {MICRO_CHECKPOINT_DIR}", flush=True)

    # 8. Post-Training Evaluation on 10 Training Samples (Format B)
    print("\n" + "=" * 80, flush=True)
    print("STEP 4: POST-TRAINING EVALUATION ON 10 TRAINING SAMPLES", flush=True)
    print("=" * 80, flush=True)
    adapted_model.eval()

    adapted_train_eval = []
    exact_matches = 0
    total_prec = 0.0
    total_rec = 0.0
    total_f1 = 0.0
    total_rouge = 0.0
    total_tf_loss = 0.0
    total_correct_tokens = 0
    total_target_tokens = 0
    repetitive_count = 0

    for idx, r in enumerate(sample_records):
        with Image.open(r["image_path"]) as im:
            rgb_img = im.convert("RGB")

        # Free generation (greedy, repetition_penalty=1.0)
        inp_gen = processor(text="<image>caption en", images=rgb_img, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_gen = adapted_model.generate(**inp_gen, max_new_tokens=40, do_sample=False, num_beams=1)
        pred_text = processor.decode(out_gen[0][inp_gen["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        first_token = processor.tokenizer.decode(out_gen[0][inp_gen["input_ids"].shape[-1]:inp_gen["input_ids"].shape[-1]+1]).strip()
        has_loop = detect_repeated_ngrams(pred_text, n=3)
        if has_loop:
            repetitive_count += 1

        gt_cap = r["target_b"]
        gt_lbls = r["labels"]
        is_exact = (pred_text.strip().lower() == gt_cap.strip().lower())
        if is_exact:
            exact_matches += 1

        lm = calculate_label_metrics(pred_text, gt_lbls)
        rf1 = compute_token_f1(pred_text, gt_cap)

        total_prec += lm["precision"]
        total_rec += lm["recall"]
        total_f1 += lm["f1"]
        total_rouge += rf1

        # Teacher-forced evaluation
        inp_tf = processor(text="<image>caption en", images=rgb_img, suffix=r["target_b"], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_tf = adapted_model(input_ids=inp_tf["input_ids"], pixel_values=inp_tf["pixel_values"])
        shift_logits_tf = out_tf.logits[:, :-1, :]
        shift_labels_tf = inp_tf["labels"][:, 1:]
        mask_tf = (shift_labels_tf != -100)
        sample_tf_loss = F.cross_entropy(shift_logits_tf[mask_tf].float(), shift_labels_tf[mask_tf]).item()
        preds_tf = shift_logits_tf[mask_tf].argmax(dim=-1)
        corr_cnt = (preds_tf == shift_labels_tf[mask_tf]).sum().item()
        tgt_cnt = mask_tf.sum().item()

        total_tf_loss += sample_tf_loss
        total_correct_tokens += corr_cnt
        total_target_tokens += tgt_cnt

        adapted_train_eval.append({
            "sample_index": idx,
            "sample_id": r["sample_id"],
            "target": gt_cap,
            "base_output": base_free_gens[idx]["generated_text"],
            "adapted_output": pred_text,
            "first_token": first_token,
            "is_exact_match": is_exact,
            "label_f1": lm["f1"],
            "label_precision": lm["precision"],
            "label_recall": lm["recall"],
            "token_f1": rf1,
            "is_repetitive": has_loop,
            "tf_loss": round(sample_tf_loss, 6),
            "tf_accuracy": round(corr_cnt / tgt_cnt * 100.0, 2)
        })
        print(f"Sample [{idx+1:02d}] FirstTok: '{first_token}' | Loop: {has_loop} | TF Acc: {corr_cnt}/{tgt_cnt} ({corr_cnt/tgt_cnt*100:.1f}%)", flush=True)
        print(f"     Target:  '{gt_cap}'", flush=True)
        print(f"     Adapted: '{pred_text}'", flush=True)

    n_samples = len(sample_records)
    avg_adapted_tf_loss = round(total_tf_loss / n_samples, 6)
    adapted_tf_acc = round(total_correct_tokens / total_target_tokens * 100.0, 2)
    em_percent = round(exact_matches / n_samples * 100.0, 2)
    avg_prec = round(total_prec / n_samples, 2)
    avg_rec = round(total_rec / n_samples, 2)
    avg_f1 = round(total_f1 / n_samples, 2)
    avg_rouge = round(total_rouge / n_samples, 2)

    print(f"\n--- Post-Training Summary on 10 Training Samples (Format B) ---", flush=True)
    print(f"  * Teacher-Forced Loss:        {avg_adapted_tf_loss:.6f}", flush=True)
    print(f"  * Teacher-Forced Accuracy:    {adapted_tf_acc}% ({total_correct_tokens}/{total_target_tokens} tokens)", flush=True)
    print(f"  * Free Gen Exact Match:       {em_percent}% ({exact_matches}/{n_samples})", flush=True)
    print(f"  * Free Gen Land-Cover F1:     {avg_f1}%", flush=True)
    print(f"  * Free Gen Token Overlap:     {avg_rouge}%", flush=True)
    print(f"  * Repetitive Loops Count:     {repetitive_count}/{n_samples}", flush=True)

    # 9. Decoding Ablation (Greedy vs Repetition Penalty 1.2)
    print("\n" + "=" * 80, flush=True)
    print("STEP 5: DECODING ABLATION (GREEDY VS REPETITION PENALTY 1.2)", flush=True)
    print("=" * 80, flush=True)
    decoding_ablation_results = []
    penalized_loops = 0

    for idx, r in enumerate(sample_records):
        with Image.open(r["image_path"]) as im:
            rgb_img = im.convert("RGB")
        inp_gen = processor(text="<image>caption en", images=rgb_img, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_pen = adapted_model.generate(**inp_gen, max_new_tokens=40, do_sample=False, num_beams=1, repetition_penalty=1.2)
        pen_text = processor.decode(out_pen[0][inp_gen["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        has_loop_pen = detect_repeated_ngrams(pen_text, n=3)
        if has_loop_pen:
            penalized_loops += 1

        decoding_ablation_results.append({
            "sample_index": idx,
            "sample_id": r["sample_id"],
            "greedy_output": adapted_train_eval[idx]["adapted_output"],
            "greedy_repetitive": adapted_train_eval[idx]["is_repetitive"],
            "penalized_output": pen_text,
            "penalized_repetitive": has_loop_pen
        })
        print(f"Sample [{idx+1:02d}] Greedy Repetitive: {adapted_train_eval[idx]['is_repetitive']} -> Penalized Repetitive: {has_loop_pen}", flush=True)
        print(f"     Greedy:    '{adapted_train_eval[idx]['adapted_output']}'", flush=True)
        print(f"     Penalized: '{pen_text}'", flush=True)

    print(f"Repetitive loops under Greedy: {repetitive_count}/10 -> under Repetition Penalty 1.2: {penalized_loops}/10", flush=True)

    # 10. Image-Conditioned Visual Sensitivity Test
    print("\n" + "=" * 80, flush=True)
    print("STEP 6: IMAGE-CONDITIONED BEHAVIOR (VISUAL SENSITIVITY)", flush=True)
    print("=" * 80, flush=True)
    # Pick sample 4 (marine_waters) and sample 7 (pastures)
    s_marine = sample_records[3]
    s_pastures = sample_records[6]
    pred_marine = adapted_train_eval[3]["adapted_output"]
    pred_pastures = adapted_train_eval[6]["adapted_output"]
    is_distinct = (pred_marine != pred_pastures)
    print(f"Marine Sample Target:   '{s_marine['target_b']}' -> Output: '{pred_marine}'", flush=True)
    print(f"Pastures Sample Target: '{s_pastures['target_b']}' -> Output: '{pred_pastures}'", flush=True)
    print(f"Outputs are distinct across different land covers: {is_distinct}", flush=True)

    # 11. Held-Out Validation Check (5 samples, no tuning on validation)
    print("\n" + "=" * 80, flush=True)
    print("STEP 7: HELD-OUT VALIDATION CHECK (5 SAMPLES WITHOUT TUNING)", flush=True)
    print("=" * 80, flush=True)
    held_out_results = []
    val_exact = 0
    val_total_f1 = 0.0

    for idx, s in enumerate(held_out_val_samples):
        with Image.open(s["image_path"]) as im:
            rgb_img = im.convert("RGB")
        target_b = build_format_b_target(s["labels"])
        inp_gen = processor(text="<image>caption en", images=rgb_img, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_gen = adapted_model.generate(**inp_gen, max_new_tokens=40, do_sample=False, num_beams=1)
        pred_text = processor.decode(out_gen[0][inp_gen["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        first_token = processor.tokenizer.decode(out_gen[0][inp_gen["input_ids"].shape[-1]:inp_gen["input_ids"].shape[-1]+1]).strip()
        has_loop = detect_repeated_ngrams(pred_text, n=3)

        is_exact = (pred_text.strip().lower() == target_b.strip().lower())
        if is_exact:
            val_exact += 1
        lm = calculate_label_metrics(pred_text, s["labels"])
        val_total_f1 += lm["f1"]

        held_out_results.append({
            "sample_index": idx,
            "sample_id": s["sample_id"],
            "target": target_b,
            "prediction": pred_text,
            "first_token": first_token,
            "is_exact_match": is_exact,
            "label_f1": lm["f1"],
            "is_repetitive": has_loop
        })
        print(f"Val [{idx+1:02d}] FirstToken: '{first_token}' | Loop: {has_loop} | F1: {lm['f1']}%", flush=True)
        print(f"     Target: '{target_b}'", flush=True)
        print(f"     Pred:   '{pred_text}'", flush=True)

    val_f1_avg = round(val_total_f1 / len(held_out_val_samples), 2)
    print(f"Held-Out Validation Summary: Exact Match={val_exact}/{len(held_out_val_samples)} | Avg Land-Cover F1={val_f1_avg}%", flush=True)

    # 12. Save JSON Artifacts
    ablation_artifact = {
        "task": "TASK 7.15D",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "objective": "Controlled target contract ablation (Format A vs Format B) and micro-overfit evaluation",
        "format_a": {
            "name": "Original PDF-Aligned Verbose Target",
            "prompt": "<image>caption en",
            "template": "Sentinel-2 remote-sensing patch in {Country} (Tile {TileID}). Land-cover categories present: {labels}. Built-up presence: {yes/no}. Water presence: {yes/no}.",
            "min_tokens": min(format_a_lengths),
            "avg_tokens": avg_len_a,
            "max_tokens": max(format_a_lengths),
            "base_tf_loss": avg_base_tf_loss_a,
            "base_tf_accuracy": avg_base_tf_acc_a
        },
        "format_b": {
            "name": "Compact Domain Target",
            "prompt": "<image>caption en",
            "template": "Land cover: {labels}. Built-up: {built_up}. Water: {water}.",
            "min_tokens": min(format_b_lengths),
            "avg_tokens": avg_len_b,
            "max_tokens": max(format_b_lengths),
            "token_reduction_percent": round((avg_len_a - avg_len_b)/avg_len_a * 100, 1),
            "base_tf_loss": avg_base_tf_loss_b,
            "base_tf_accuracy": avg_base_tf_acc_b
        },
        "base_free_generations": base_free_gens,
        "sample_records": sample_records
    }

    with open(ABLATION_JSON_FILE, "w", encoding="utf-8") as f:
        json.dump(ablation_artifact, f, indent=2)
    print(f"\nSaved {ABLATION_JSON_FILE}", flush=True)

    micro_results_artifact = {
        "task": "TASK 7.15D",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "micro_training": {
            "target_format": "Format B (Compact Domain Target)",
            "prompt": "<image>caption en",
            "samples_count": len(sample_records),
            "steps_total": steps_total,
            "learning_rate": 2e-4,
            "lora_r": 8,
            "lora_alpha": 16,
            "target_modules": ["q_proj", "v_proj"],
            "initial_loss": micro_training_history[0]["loss"],
            "final_loss": micro_training_history[-1]["loss"],
            "duration_seconds": training_duration,
            "history": micro_training_history
        },
        "post_training_train_eval": {
            "num_samples": n_samples,
            "teacher_forced_loss": avg_adapted_tf_loss,
            "teacher_forced_accuracy": adapted_tf_acc,
            "free_gen_exact_match_percent": em_percent,
            "free_gen_land_cover_precision": avg_prec,
            "free_gen_land_cover_recall": avg_rec,
            "free_gen_land_cover_f1": avg_f1,
            "free_gen_token_f1_rouge": avg_rouge,
            "repetitive_loops_count": repetitive_count,
            "per_sample": adapted_train_eval
        },
        "decoding_ablation": {
            "greedy_loops": repetitive_count,
            "penalized_loops_rep_1_2": penalized_loops,
            "samples": decoding_ablation_results
        },
        "image_conditioned_test": {
            "sample_marine": pred_marine,
            "sample_pastures": pred_pastures,
            "is_distinct": is_distinct
        },
        "held_out_validation_eval": {
            "num_samples": len(held_out_val_samples),
            "exact_match_count": val_exact,
            "avg_land_cover_f1": val_f1_avg,
            "samples": held_out_results
        }
    }

    with open(MICRO_RESULTS_JSON_FILE, "w", encoding="utf-8") as f:
        json.dump(micro_results_artifact, f, indent=2)
    print(f"Saved {MICRO_RESULTS_JSON_FILE}", flush=True)

    print("\n" + "=" * 80, flush=True)
    print("TASK 7.15D CONTRACT ABLATION COMPLETE (SUCCESS)", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    run_contract_ablation()
