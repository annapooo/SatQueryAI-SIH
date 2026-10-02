"""
SatQuery AI - Task 7.15E: Prompt Prefix Contract Ablation
Investigates the effect of prompt-prefix choice on PaliGemma 2's starting prior,
first-token generation, repetition behavior, and autonomous land-cover prediction.

Tests 3 Candidate Prompts:
- Prompt A: <image>caption en
- Prompt B: <image>describe land cover
- Prompt C: <image>answer en describe land cover

Executes:
1. Prompt Tokenization & First-Token Prior Analysis
2. Base Model Probe across 10 fixed BigEarthNet training patches
3. Evaluation of existing Task 7.15D Checkpoint on Prompt A vs B vs C
4. Controlled Micro-Training Experiment on Prompt B (<image>describe land cover) + Target v2
5. Post-Training Evaluation (Teacher-Forced vs Free Generation on training samples)
6. Decoding Ablation (Greedy vs Repetition Penalty 1.2)
7. Held-Out Validation Check (5 held-out samples without tuning)
8. Export of structured JSON artifacts and prompt specification
"""

import os
import sys
import gc
import json
import time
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
from scripts.experiments.run_task_7_15D_contract_ablation import (
    build_format_b_target,
    detect_repeated_ngrams,
    TRAIN_MANIFEST,
    VAL_MANIFEST
)

TASK_715D_CHECKPOINT_DIR = "outputs/checkpoints/qlora_bigearthnet_contract_micro_v1"
TASK_715E_CHECKPOINT_DIR = "outputs/checkpoints/qlora_bigearthnet_prompt_micro_v1"

PROMPT_ABLATION_JSON = "results/task_7_15E_prompt_ablation.json"
PROMPT_EXAMPLES_JSON = "results/task_7_15E_prompt_generation_examples.json"
MICRO_TRAIN_JSON = "results/task_7_15E_micro_training.json"

PROMPT_A = "<image>caption en"
PROMPT_B = "<image>describe land cover"
PROMPT_C = "<image>answer en describe land cover"

CANDIDATE_PROMPTS = [
    {"id": "prompt_a", "text": PROMPT_A, "type": "standard_caption_task_token"},
    {"id": "prompt_b", "text": PROMPT_B, "type": "minimal_natural_language_instruction"},
    {"id": "prompt_c", "text": PROMPT_C, "type": "vqa_task_prefix_instruction"}
]


def run_prompt_ablation():
    print("=" * 80, flush=True)
    print("TASK 7.15E: PROMPT PREFIX CONTRACT ABLATION", flush=True)
    print("=" * 80, flush=True)

    # 1. Load the fixed 10 training samples across 5 tiles
    from scratch.select_10_samples import selected as train_10_samples
    print(f"Loaded {len(train_10_samples)} fixed diagnostic training samples across 5 tiles.", flush=True)

    # 2. Load 5 held-out validation samples
    with open(VAL_MANIFEST, "r", encoding="utf-8") as f:
        all_val_samples = [json.loads(line) for line in f if line.strip()]
    val_indices = [0, 50, 100, 200, 400]
    held_out_val_samples = [all_val_samples[i] for i in val_indices]
    print(f"Loaded {len(held_out_val_samples)} held-out validation samples.", flush=True)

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

    # 4. Tokenization Analysis of Candidate Prompts
    print("\n--- 1. Prompt Tokenization Analysis ---", flush=True)
    tokenization_analysis = []
    for p in CANDIDATE_PROMPTS:
        text_no_img = p["text"].replace("<image>", "")
        tok_ids = processor.tokenizer.encode(text_no_img, add_special_tokens=False)
        tok_pieces = [processor.tokenizer.decode([t]) for t in tok_ids]
        tokenization_analysis.append({
            "prompt_id": p["id"],
            "prompt_text": p["text"],
            "prompt_type": p["type"],
            "token_ids": tok_ids,
            "token_pieces": tok_pieces,
            "num_tokens": len(tok_ids)
        })
        print(f"  * {p['id']} ('{p['text']}'): {len(tok_ids)} tokens -> {tok_pieces}", flush=True)

    # 5. Base Model First-Token Probe & Free Generation across 10 Samples
    print("\n--- 2. Base Model First-Token Probe (10 Diagnostic Samples) ---", flush=True)
    base_probe_results = {p["id"]: [] for p in CANDIDATE_PROMPTS}
    sample_records = []

    for s_idx, s in enumerate(train_10_samples):
        target_v2 = build_format_b_target(s["labels"])
        sample_records.append({
            "sample_index": s_idx,
            "sample_id": s["sample_id"],
            "tile": s["metadata"].get("tile_id"),
            "country": s["metadata"].get("country"),
            "labels": s["labels"],
            "target_v2": target_v2,
            "image_path": s["image_path"]
        })
        with Image.open(s["image_path"]) as im:
            rgb_img = im.convert("RGB")

        for p in CANDIDATE_PROMPTS:
            inp = processor(text=p["text"], images=rgb_img, return_tensors="pt").to("cuda")
            with torch.no_grad():
                out = base_model.generate(**inp, max_new_tokens=30, do_sample=False, num_beams=1)
            gen_text = processor.decode(out[0][inp["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
            first_tok_id = out[0][inp["input_ids"].shape[-1]:inp["input_ids"].shape[-1]+1].item()
            first_tok_str = processor.tokenizer.decode([first_tok_id]).strip()
            first_5_ids = out[0][inp["input_ids"].shape[-1]:inp["input_ids"].shape[-1]+5].tolist()
            first_5_tokens = [processor.tokenizer.decode([t]).strip() for t in first_5_ids]
            has_loop = detect_repeated_ngrams(gen_text, n=3)

            lm = calculate_label_metrics(gen_text, s["labels"])
            rf1 = compute_token_f1(gen_text, target_v2)

            base_probe_results[p["id"]].append({
                "sample_index": s_idx,
                "sample_id": s["sample_id"],
                "first_token": first_tok_str,
                "first_5_tokens": first_5_tokens,
                "generated_text": gen_text,
                "is_repetitive": has_loop,
                "label_f1": lm["f1"],
                "token_f1": rf1
            })

    # Summary of Base Model Probe
    base_summary = {}
    for p in CANDIDATE_PROMPTS:
        p_id = p["id"]
        first_toks = Counter(r["first_token"] for r in base_probe_results[p_id])
        loop_cnt = sum(1 for r in base_probe_results[p_id] if r["is_repetitive"])
        avg_rf1 = round(sum(r["token_f1"] for r in base_probe_results[p_id]) / len(train_10_samples), 2)
        base_summary[p_id] = {
            "prompt_text": p["text"],
            "first_token_counts": dict(first_toks),
            "repetitive_count": loop_cnt,
            "avg_token_f1": avg_rf1
        }
        print(f"  * Base + {p['text']}: First Tokens={dict(first_toks)} | Loops={loop_cnt}/10 | Avg ROUGE-1={avg_rf1}%", flush=True)

    # 6. Evaluate Existing Task 7.15D Checkpoint on Prompt A vs Prompt B vs Prompt C
    print("\n" + "=" * 80, flush=True)
    print("STEP 3: EVALUATING TASK 7.15D CHECKPOINT ON PROMPT A vs B vs C", flush=True)
    print("=" * 80, flush=True)
    adapted_715d_model = PeftModel.from_pretrained(base_model, TASK_715D_CHECKPOINT_DIR)
    adapted_715d_model.eval()

    eval_715d_results = {p["id"]: {"greedy": [], "penalized": []} for p in CANDIDATE_PROMPTS}

    for s_idx, r in enumerate(sample_records):
        with Image.open(r["image_path"]) as im:
            rgb_img = im.convert("RGB")

        for p in CANDIDATE_PROMPTS:
            p_id = p["id"]
            inp = processor(text=p["text"], images=rgb_img, return_tensors="pt").to("cuda")

            # Greedy
            with torch.no_grad():
                out_greedy = adapted_715d_model.generate(**inp, max_new_tokens=30, do_sample=False, num_beams=1)
            text_greedy = processor.decode(out_greedy[0][inp["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
            first_tok_greedy = processor.tokenizer.decode(out_greedy[0][inp["input_ids"].shape[-1]:inp["input_ids"].shape[-1]+1]).strip()
            loop_greedy = detect_repeated_ngrams(text_greedy, n=3)

            # Penalized
            with torch.no_grad():
                out_pen = adapted_715d_model.generate(**inp, max_new_tokens=30, do_sample=False, num_beams=1, repetition_penalty=1.2)
            text_pen = processor.decode(out_pen[0][inp["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
            first_tok_pen = processor.tokenizer.decode(out_pen[0][inp["input_ids"].shape[-1]:inp["input_ids"].shape[-1]+1]).strip()
            loop_pen = detect_repeated_ngrams(text_pen, n=3)

            eval_715d_results[p_id]["greedy"].append({
                "sample_index": s_idx,
                "first_token": first_tok_greedy,
                "generated_text": text_greedy,
                "is_repetitive": loop_greedy
            })
            eval_715d_results[p_id]["penalized"].append({
                "sample_index": s_idx,
                "first_token": first_tok_pen,
                "generated_text": text_pen,
                "is_repetitive": loop_pen
            })

    print("Task 7.15D Checkpoint Summary across Prompts:", flush=True)
    summary_715d = {}
    for p in CANDIDATE_PROMPTS:
        p_id = p["id"]
        g_first = Counter(r["first_token"] for r in eval_715d_results[p_id]["greedy"])
        g_loops = sum(1 for r in eval_715d_results[p_id]["greedy"] if r["is_repetitive"])
        p_loops = sum(1 for r in eval_715d_results[p_id]["penalized"] if r["is_repetitive"])
        summary_715d[p_id] = {
            "first_tokens_greedy": dict(g_first),
            "greedy_loops": g_loops,
            "penalized_loops": p_loops
        }
        print(f"  * Checkpoint 7.15D + {p['text']}: FirstTokens={dict(g_first)} | GreedyLoops={g_loops}/10 | PenLoops={p_loops}/10", flush=True)

    # Clean up 7.15D adapter to prepare for fresh micro-training
    del adapted_715d_model
    gc.collect()
    torch.cuda.empty_cache()

    # 7. Controlled Micro-Training Experiment on Prompt B (<image>describe land cover) + Target v2
    print("\n" + "=" * 80, flush=True)
    print("STEP 4: MICRO-TRAINING EXPERIMENT ON PROMPT B (<image>describe land cover) + TARGET V2", flush=True)
    print("=" * 80, flush=True)

    # Reload fresh base model for isolated training
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    base_model = PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=quant_config,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    adapted_model_b = get_peft_model(base_model, lora_config)
    adapted_model_b.train()

    optimizer = torch.optim.AdamW(adapted_model_b.parameters(), lr=2e-4, weight_decay=0.01)

    micro_b_history = []
    start_time = time.time()
    steps_total = 20

    print(f"Beginning 20 micro-optimization steps on Prompt B ('{PROMPT_B}') + Target v2...", flush=True)
    for step in range(steps_total):
        s_idx = step % len(sample_records)
        sample = sample_records[s_idx]
        with Image.open(sample["image_path"]) as im:
            rgb_img = im.convert("RGB")

        inputs = processor(text=PROMPT_B, images=rgb_img, suffix=sample["target_v2"], return_tensors="pt")
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

        optimizer.zero_grad()
        outputs = adapted_model_b(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            attention_mask=inputs.get("attention_mask", None)
        )

        shift_logits = outputs.logits[:, :-1, :]
        shift_labels = inputs["labels"][:, 1:]
        mask = (shift_labels != -100)
        loss = F.cross_entropy(shift_logits[mask].float(), shift_labels[mask])

        loss.backward()

        grad_norm = 0.0
        for p in adapted_model_b.parameters():
            if p.requires_grad and p.grad is not None:
                grad_norm += p.grad.data.norm(2).item() ** 2
        grad_norm = grad_norm ** 0.5

        optimizer.step()

        loss_val = round(loss.item(), 6)
        micro_b_history.append({
            "step": step + 1,
            "sample_index": s_idx,
            "sample_id": sample["sample_id"],
            "loss": loss_val,
            "grad_norm": round(grad_norm, 6)
        })

        if (step + 1) % 5 == 0 or step == 0:
            print(f"  [Step {step+1:02d}/{steps_total}] Sample {s_idx+1:02d} | Loss: {loss_val:.6f} | GradNorm: {grad_norm:.6f}", flush=True)

    training_duration_b = round(time.time() - start_time, 2)
    print(f"Micro-training on Prompt B completed in {training_duration_b}s. Initial Loss: {micro_b_history[0]['loss']:.4f} -> Final Loss: {micro_b_history[-1]['loss']:.4f}", flush=True)

    # Save Checkpoint
    os.makedirs(TASK_715E_CHECKPOINT_DIR, exist_ok=True)
    adapted_model_b.save_pretrained(TASK_715E_CHECKPOINT_DIR)
    processor.save_pretrained(TASK_715E_CHECKPOINT_DIR)
    print(f"Saved Prompt B checkpoint to {TASK_715E_CHECKPOINT_DIR}", flush=True)

    # 8. Post-Training Evaluation of Prompt B Adapter
    print("\n" + "=" * 80, flush=True)
    print("STEP 5: POST-TRAINING EVALUATION OF PROMPT B ADAPTER (10 TRAINING SAMPLES)", flush=True)
    print("=" * 80, flush=True)
    adapted_model_b.eval()

    adapted_b_eval = []
    exact_matches = 0
    total_prec = 0.0
    total_rec = 0.0
    total_f1 = 0.0
    total_rouge = 0.0
    total_tf_loss = 0.0
    total_correct_tokens = 0
    total_target_tokens = 0
    repetitive_count = 0
    target_aligned_first_tokens = 0

    for s_idx, r in enumerate(sample_records):
        with Image.open(r["image_path"]) as im:
            rgb_img = im.convert("RGB")

        # Free generation (greedy)
        inp_gen = processor(text=PROMPT_B, images=rgb_img, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_gen = adapted_model_b.generate(**inp_gen, max_new_tokens=35, do_sample=False, num_beams=1)
        pred_text = processor.decode(out_gen[0][inp_gen["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        first_token = processor.tokenizer.decode(out_gen[0][inp_gen["input_ids"].shape[-1]:inp_gen["input_ids"].shape[-1]+1]).strip()
        has_loop = detect_repeated_ngrams(pred_text, n=3)
        if has_loop:
            repetitive_count += 1

        is_first_tok_target_aligned = first_token.lower() in ["land", "land cover"]
        if is_first_tok_target_aligned:
            target_aligned_first_tokens += 1

        gt_cap = r["target_v2"]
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
        inp_tf = processor(text=PROMPT_B, images=rgb_img, suffix=r["target_v2"], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_tf = adapted_model_b(input_ids=inp_tf["input_ids"], pixel_values=inp_tf["pixel_values"])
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

        adapted_b_eval.append({
            "sample_index": s_idx,
            "sample_id": r["sample_id"],
            "target": gt_cap,
            "adapted_output": pred_text,
            "first_token": first_token,
            "first_token_target_aligned": is_first_tok_target_aligned,
            "is_exact_match": is_exact,
            "label_f1": lm["f1"],
            "token_f1": rf1,
            "is_repetitive": has_loop,
            "tf_loss": round(sample_tf_loss, 6),
            "tf_accuracy": round(corr_cnt / tgt_cnt * 100.0, 2)
        })
        print(f"Sample [{s_idx+1:02d}] FirstTok: '{first_token}' (Aligned={is_first_tok_target_aligned}) | Loop: {has_loop}", flush=True)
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
    first_tok_success_rate = round(target_aligned_first_tokens / n_samples * 100.0, 2)

    print(f"\n--- Post-Training Summary (Prompt B: '{PROMPT_B}' + Target v2) ---", flush=True)
    print(f"  * Teacher-Forced Loss:            {avg_adapted_tf_loss:.6f}", flush=True)
    print(f"  * Teacher-Forced Accuracy:        {adapted_tf_acc}% ({total_correct_tokens}/{total_target_tokens} tokens)", flush=True)
    print(f"  * First-Token Success Rate:       {first_tok_success_rate}% ({target_aligned_first_tokens}/{n_samples})", flush=True)
    print(f"  * Free Gen Exact Match:           {em_percent}% ({exact_matches}/{n_samples})", flush=True)
    print(f"  * Free Gen Land-Cover F1:         {avg_f1}%", flush=True)
    print(f"  * Free Gen Token Overlap (ROUGE): {avg_rouge}%", flush=True)
    print(f"  * Repetitive Loops Count:         {repetitive_count}/{n_samples}", flush=True)

    # 9. Decoding Ablation on Prompt B Adapter
    print("\n" + "=" * 80, flush=True)
    print("STEP 6: DECODING ABLATION ON PROMPT B ADAPTER (GREEDY VS REP PEN 1.2)", flush=True)
    print("=" * 80, flush=True)
    decoding_ablation_results = []
    penalized_loops = 0

    for s_idx, r in enumerate(sample_records):
        with Image.open(r["image_path"]) as im:
            rgb_img = im.convert("RGB")
        inp_gen = processor(text=PROMPT_B, images=rgb_img, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_pen = adapted_model_b.generate(**inp_gen, max_new_tokens=35, do_sample=False, num_beams=1, repetition_penalty=1.2)
        pen_text = processor.decode(out_pen[0][inp_gen["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        has_loop_pen = detect_repeated_ngrams(pen_text, n=3)
        if has_loop_pen:
            penalized_loops += 1

        decoding_ablation_results.append({
            "sample_index": s_idx,
            "sample_id": r["sample_id"],
            "greedy_output": adapted_b_eval[s_idx]["adapted_output"],
            "greedy_repetitive": adapted_b_eval[s_idx]["is_repetitive"],
            "penalized_output": pen_text,
            "penalized_repetitive": has_loop_pen
        })
        print(f"Sample [{s_idx+1:02d}] Greedy Loop: {adapted_b_eval[s_idx]['is_repetitive']} -> Pen Loop: {has_loop_pen}", flush=True)
        print(f"     Greedy:    '{adapted_b_eval[s_idx]['adapted_output']}'", flush=True)
        print(f"     Penalized: '{pen_text}'", flush=True)

    print(f"Repetitive loops on Prompt B Adapter: Greedy={repetitive_count}/10 -> Penalized={penalized_loops}/10", flush=True)

    # 10. Held-Out Validation Check on Prompt B Adapter (5 samples)
    print("\n" + "=" * 80, flush=True)
    print("STEP 7: HELD-OUT VALIDATION CHECK ON PROMPT B ADAPTER (5 SAMPLES)", flush=True)
    print("=" * 80, flush=True)
    held_out_val_eval = []
    val_exact = 0
    val_total_f1 = 0.0

    for v_idx, s in enumerate(held_out_val_samples):
        with Image.open(s["image_path"]) as im:
            rgb_img = im.convert("RGB")
        target_v2 = build_format_b_target(s["labels"])
        inp_gen = processor(text=PROMPT_B, images=rgb_img, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_gen = adapted_model_b.generate(**inp_gen, max_new_tokens=35, do_sample=False, num_beams=1)
        pred_text = processor.decode(out_gen[0][inp_gen["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        first_token = processor.tokenizer.decode(out_gen[0][inp_gen["input_ids"].shape[-1]:inp_gen["input_ids"].shape[-1]+1]).strip()
        has_loop = detect_repeated_ngrams(pred_text, n=3)

        is_exact = (pred_text.strip().lower() == target_v2.strip().lower())
        if is_exact:
            val_exact += 1
        lm = calculate_label_metrics(pred_text, s["labels"])
        val_total_f1 += lm["f1"]

        held_out_val_eval.append({
            "sample_index": v_idx,
            "sample_id": s["sample_id"],
            "target": target_v2,
            "prediction": pred_text,
            "first_token": first_token,
            "is_exact_match": is_exact,
            "label_f1": lm["f1"],
            "is_repetitive": has_loop
        })
        print(f"Val [{v_idx+1:02d}] FirstToken: '{first_token}' | Loop: {has_loop} | F1: {lm['f1']}%", flush=True)
        print(f"     Target: '{target_v2}'", flush=True)
        print(f"     Pred:   '{pred_text}'", flush=True)

    val_f1_avg = round(val_total_f1 / len(held_out_val_samples), 2)
    print(f"Held-Out Validation Summary (Prompt B Adapter): Exact Match={val_exact}/{len(held_out_val_samples)} | Avg F1={val_f1_avg}%", flush=True)

    # 11. Write JSON Artifacts
    prompt_ablation_artifact = {
        "task": "TASK 7.15E",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "objective": "Prompt prefix contract ablation across candidate prompts and micro-training evaluation",
        "candidate_prompts": CANDIDATE_PROMPTS,
        "tokenization_analysis": tokenization_analysis,
        "base_model_summary": base_summary,
        "task_715d_checkpoint_summary": summary_715d,
        "prompt_b_micro_adapter_summary": {
            "prompt_text": PROMPT_B,
            "training_initial_loss": micro_b_history[0]["loss"],
            "training_final_loss": micro_b_history[-1]["loss"],
            "teacher_forced_loss": avg_adapted_tf_loss,
            "teacher_forced_accuracy": adapted_tf_acc,
            "first_token_success_rate": first_tok_success_rate,
            "free_gen_exact_match_percent": em_percent,
            "free_gen_land_cover_f1": avg_f1,
            "greedy_loops": repetitive_count,
            "penalized_loops": penalized_loops,
            "held_out_val_exact_match": val_exact,
            "held_out_val_avg_f1": val_f1_avg
        }
    }
    with open(PROMPT_ABLATION_JSON, "w", encoding="utf-8") as f:
        json.dump(prompt_ablation_artifact, f, indent=2)
    print(f"\nSaved {PROMPT_ABLATION_JSON}", flush=True)

    examples_artifact = {
        "task": "TASK 7.15E",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_model_generations": base_probe_results,
        "task_715d_checkpoint_generations": eval_715d_results,
        "prompt_b_adapted_generations": adapted_b_eval,
        "decoding_ablation": decoding_ablation_results,
        "held_out_validation": held_out_val_eval
    }
    with open(PROMPT_EXAMPLES_JSON, "w", encoding="utf-8") as f:
        json.dump(examples_artifact, f, indent=2)
    print(f"Saved {PROMPT_EXAMPLES_JSON}", flush=True)

    micro_train_artifact = {
        "task": "TASK 7.15E",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "micro_training": {
            "prompt": PROMPT_B,
            "target_format": "Target v2 (Compact Domain Target)",
            "samples_count": len(sample_records),
            "steps_total": steps_total,
            "learning_rate": 2e-4,
            "lora_r": 8,
            "lora_alpha": 16,
            "target_modules": ["q_proj", "v_proj"],
            "initial_loss": micro_b_history[0]["loss"],
            "final_loss": micro_b_history[-1]["loss"],
            "duration_seconds": training_duration_b,
            "history": micro_b_history
        }
    }
    with open(MICRO_TRAIN_JSON, "w", encoding="utf-8") as f:
        json.dump(micro_train_artifact, f, indent=2)
    print(f"Saved {MICRO_TRAIN_JSON}", flush=True)

    print("\n" + "=" * 80, flush=True)
    print("TASK 7.15E PROMPT ABLATION EXECUTION COMPLETE (SUCCESS)", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    run_prompt_ablation()
