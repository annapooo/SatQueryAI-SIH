"""
SatQuery AI — Task 7.18B: Throughput & Batch Size Benchmark
Evaluates candidate batch sizes (1, 2, 4) on VRSBench development samples.
Measures:
- Peak GPU VRAM (MiB)
- Total execution time
- Seconds per sample
- Samples per second
- Generated token throughput
- Equivalence against batch_size=1 baseline
- BLEU-4 and CIDEr scores
- Output validity
"""

import os
import sys
import gc
import time
import json
import numpy as np
from PIL import Image
from typing import List, Dict, Any, Tuple

import torch
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath("."))
from eval.common.manifest import load_manifest
from eval.vrsbench.protocol import VRSBENCH_CAPTION_PROMPT, VRSBENCH_GENERATION_DEFAULTS, normalize_caption
from eval.vrsbench.metrics import compute_bleu, compute_cider, compute_captioning_diagnostics

CHECKPOINT_DIR = "outputs/checkpoints/qlora_vrsbench_captioning_v1"
BASE_MODEL_ID = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
MANIFEST_PATH = "data/manifests/vrsbench_caption_dev_split.jsonl"


def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_batch_evaluation(
    model,
    processor,
    records: List[Dict[str, Any]],
    batch_size: int,
    max_new_tokens: int = 64
) -> Tuple[Dict[str, Any], List[str], List[float]]:
    """Runs evaluation with specified batch size and returns telemetry."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    sync_cuda()

    total_samples = len(records)
    predictions = []
    latencies_per_batch = []
    total_tokens_generated = 0

    t_start = time.perf_counter()

    for i in range(0, total_samples, batch_size):
        batch_records = records[i : i + batch_size]
        actual_bs = len(batch_records)

        images = []
        for r in batch_records:
            with Image.open(r["image_path"]) as im:
                images.append(im.convert("RGB"))

        prompts = [VRSBENCH_CAPTION_PROMPT] * actual_bs

        # Batched preprocessing
        inputs = processor(
            text=prompts,
            images=images,
            return_tensors="pt",
            padding=True
        )
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

        in_len = inputs["input_ids"].shape[-1]

        sync_cuda()
        t0 = time.perf_counter()

        with torch.inference_mode():
            out_tokens = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                num_beams=1,
                use_cache=True
            )

        sync_cuda()
        batch_lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_per_batch.append(batch_lat_ms)

        for b in range(actual_bs):
            gen_toks = out_tokens[b][in_len:]
            total_tokens_generated += len(gen_toks)
            raw_pred = processor.decode(gen_toks, skip_special_tokens=True).strip()
            norm_pred = normalize_caption(raw_pred)
            predictions.append(norm_pred)

    total_time_sec = time.perf_counter() - t_start
    sync_cuda()

    peak_vram_mb = 0.0
    if torch.cuda.is_available():
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    sec_per_sample = total_time_sec / float(total_samples) if total_samples > 0 else 0.0
    samples_per_sec = float(total_samples) / total_time_sec if total_time_sec > 0 else 0.0
    tokens_per_sec = float(total_tokens_generated) / total_time_sec if total_time_sec > 0 else 0.0

    telemetry = {
        "batch_size": batch_size,
        "sample_count": total_samples,
        "total_time_seconds": round(total_time_sec, 2),
        "seconds_per_sample": round(sec_per_sample, 3),
        "samples_per_second": round(samples_per_sec, 4),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "total_tokens_generated": total_tokens_generated,
        "tokens_per_second": round(tokens_per_sec, 2),
        "mean_batch_latency_ms": round(float(np.mean(latencies_per_batch)), 1)
    }

    return telemetry, predictions, latencies_per_batch


def main():
    print("==================================================================")
    print(" SATQUERY AI — TASK 7.18B: BATCH SIZE & THROUGHPUT BENCHMARK ")
    print("==================================================================")

    # 1. Load fresh model
    print(f"[Benchmark] Loading processor from: {BASE_MODEL_ID}")
    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)

    print(f"[Benchmark] Loading 4-bit PaliGemma 2 base model...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    base_model = PaliGemmaForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=torch.float16
    )

    print(f"[Benchmark] Loading PEFT adapter from: {CHECKPOINT_DIR}...")
    model = PeftModel.from_pretrained(base_model, CHECKPOINT_DIR)
    model.eval()
    model.config.use_cache = True
    print("[Benchmark] Model loaded successfully.")

    # 2. Load fixed 10-sample benchmark slice (for rapid, safe multi-batch exploration)
    all_dev_records = load_manifest(MANIFEST_PATH)
    test_slice = all_dev_records[:10]
    ground_truths = [[normalize_caption(r["ground_truth_caption"])] for r in test_slice]
    print(f"[Benchmark] Testing candidate configurations on {len(test_slice)} dev samples.")

    # Warm-up
    warm_img = Image.open(test_slice[0]["image_path"]).convert("RGB")
    warm_inputs = processor(text=VRSBENCH_CAPTION_PROMPT, images=warm_img, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        _ = model.generate(**warm_inputs, max_new_tokens=4, do_sample=False)
    sync_cuda()

    candidate_batches = [1, 2, 4]
    results_by_batch = {}
    baseline_preds = None

    for bs in candidate_batches:
        print(f"\n>>> Running Benchmark: batch_size = {bs} ...")
        try:
            telemetry, preds, _ = run_batch_evaluation(
                model=model,
                processor=processor,
                records=test_slice,
                batch_size=bs,
                max_new_tokens=64
            )

            # Compute BLEU and CIDEr
            bleu = compute_bleu(preds, ground_truths)
            cider = compute_cider(preds, ground_truths)
            diag = compute_captioning_diagnostics(preds, ground_truths)

            # Compare outputs against batch_size=1 baseline
            if bs == 1:
                baseline_preds = preds
                equiv = True
                equiv_mismatches = 0
            else:
                mismatches = sum(1 for p1, pb in zip(baseline_preds, preds) if p1 != pb)
                equiv = (mismatches == 0)
                equiv_mismatches = mismatches

            telemetry["BLEU-1"] = bleu["BLEU-1"]
            telemetry["BLEU-4"] = bleu["BLEU-4"]
            telemetry["CIDEr"] = cider["CIDEr"]
            telemetry["brevity_penalty"] = bleu["brevity_penalty"]
            telemetry["mean_hyp_tokens"] = diag["mean_hypothesis_tokens"]
            telemetry["output_equivalence_to_bs1"] = equiv
            telemetry["equivalence_mismatches"] = equiv_mismatches
            telemetry["status"] = "SUCCESS"

            results_by_batch[f"batch_{bs}"] = telemetry
            print(f"  * Total Time:       {telemetry['total_time_seconds']}s")
            print(f"  * Seconds / Sample: {telemetry['seconds_per_sample']}s ({telemetry['samples_per_second']:.3f} samples/s)")
            print(f"  * Peak VRAM:        {telemetry['peak_vram_mb']} MiB")
            print(f"  * BLEU-4:           {telemetry['BLEU-4']}%")
            print(f"  * CIDEr:            {telemetry['CIDEr']}")
            print(f"  * Equivalence:      {'EXACT MATCH (0 mismatches)' if equiv else f'{equiv_mismatches} mismatches'}")

        except torch.cuda.OutOfMemoryError as oom:
            print(f"  * CUDA OOM at batch_size = {bs}!")
            results_by_batch[f"batch_{bs}"] = {
                "batch_size": bs,
                "status": "CUDA_OUT_OF_MEMORY",
                "peak_vram_mb": 4096.0
            }
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            break
        except Exception as e:
            print(f"  * Error at batch_size = {bs}: {e}")
            results_by_batch[f"batch_{bs}"] = {
                "batch_size": bs,
                "status": f"ERROR: {str(e)}"
            }
            break

    # Calculate Speedups
    bs1_sec = results_by_batch.get("batch_1", {}).get("seconds_per_sample", 17.4)
    for bs_key, res in results_by_batch.items():
        if res.get("status") == "SUCCESS":
            sec = res["seconds_per_sample"]
            speedup = bs1_sec / sec if sec > 0 else 0.0
            res["speedup_vs_bs1"] = round(speedup, 2)
            # Estimate full 9350 official evaluation runtime
            full_est_sec = 9350 * sec
            res["full_9350_est_hours"] = round(full_est_sec / 3600.0, 2)

    # Save benchmark artifact
    output_path = "results/task_7_18B_vrsbench_throughput_benchmark.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results_by_batch, f, indent=2)
    print(f"\n[Benchmark] Results saved to: {output_path}")

    # Summary Table
    print("\n==================================================================")
    print(" BENCHMARK SUMMARY & FULL RUNTIME PROJECTIONS ")
    print("==================================================================")
    print(f"{'Config':<10} | {'Sec/Sample':<12} | {'Speedup':<8} | {'Peak VRAM':<10} | {'BLEU-4':<8} | {'CIDEr':<8} | {'9,350 Est Runtime':<18}")
    print("-" * 80)
    for k, v in results_by_batch.items():
        if v.get("status") == "SUCCESS":
            print(f"{k:<10} | {v['seconds_per_sample']:<12.3f} | {v.get('speedup_vs_bs1', 1.0):<8.2f}x | {v['peak_vram_mb']:<7.1f}MB | {v['BLEU-4']:<8.2f} | {v['CIDEr']:<8.3f} | {v.get('full_9350_est_hours', 0.0):<6.1f} hours")
        else:
            print(f"{k:<10} | {v.get('status')}")
    print("==================================================================")


if __name__ == "__main__":
    main()
