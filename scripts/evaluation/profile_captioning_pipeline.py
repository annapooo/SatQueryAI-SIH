"""
SatQuery AI — Task 7.18B: Fine-Grained Latency Profiler for VRSBench Captioning
Instruments every stage of inference:
1. Image I/O from disk
2. Tokenization & image preprocessing (Processor)
3. Input transfer to GPU
4. Model prefill (first token latency)
5. Autoregressive decoding (generation loop for tokens 2..N)
6. Output decoding (Tokenizer detokenize + normalization)
7. Persistence overhead
"""

import os
import sys
import time
import json
import numpy as np
from PIL import Image

import torch
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath("."))
from eval.common.manifest import load_manifest
from eval.vrsbench.protocol import VRSBENCH_CAPTION_PROMPT, normalize_caption

CHECKPOINT_DIR = "outputs/checkpoints/qlora_vrsbench_captioning_v1"
BASE_MODEL_ID = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
MANIFEST_PATH = "data/manifests/vrsbench_caption_dev_split.jsonl"


def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    print("==================================================================")
    print(" SATQUERY AI — TASK 7.18B: INFERENCE STAGE PROFILER ")
    print("==================================================================")

    # 1. Measure Base Model Load Time
    sync_cuda()
    t0_base = time.perf_counter()
    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)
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
    sync_cuda()
    t_base_load = (time.perf_counter() - t0_base) * 1000.0
    print(f"[Profiler] Base Model Load: {t_base_load:.1f} ms")

    # 2. Measure Checkpoint / Adapter Load Time
    sync_cuda()
    t0_peft = time.perf_counter()
    model = PeftModel.from_pretrained(base_model, CHECKPOINT_DIR)
    model.eval()
    model.config.use_cache = True
    sync_cuda()
    t_peft_load = (time.perf_counter() - t0_peft) * 1000.0
    print(f"[Profiler] PEFT Adapter Load: {t_peft_load:.1f} ms")

    # Load 5 test samples for profiling
    records = load_manifest(MANIFEST_PATH)[:5]
    print(f"[Profiler] Profiling {len(records)} test samples...")

    # Warm-up pass
    first_img = Image.open(records[0]["image_path"]).convert("RGB")
    warm_inputs = processor(text=VRSBENCH_CAPTION_PROMPT, images=first_img, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        _ = model.generate(**warm_inputs, max_new_tokens=4, do_sample=False)
    sync_cuda()

    timings = {
        "image_io_ms": [],
        "preprocessing_ms": [],
        "gpu_transfer_ms": [],
        "model_prefill_ms": [],
        "autoregressive_decoding_ms": [],
        "detokenize_postprocess_ms": [],
        "jsonl_disk_write_ms": [],
        "total_sample_ms": []
    }

    dummy_jsonl = "scratch/profiler_dummy.jsonl"
    if os.path.exists(dummy_jsonl):
        os.remove(dummy_jsonl)

    for idx, rec in enumerate(records):
        sync_cuda()
        t_sample_start = time.perf_counter()

        # Step 3: Image I/O from disk
        t0 = time.perf_counter()
        img_path = rec["image_path"]
        with Image.open(img_path) as im:
            rgb_img = im.convert("RGB")
        sync_cuda()
        t_io = (time.perf_counter() - t0) * 1000.0
        timings["image_io_ms"].append(t_io)

        # Step 4 & 5: Preprocessing and tokenization (CPU)
        t0 = time.perf_counter()
        inputs = processor(text=VRSBENCH_CAPTION_PROMPT, images=rgb_img, return_tensors="pt")
        sync_cuda()
        t_prep = (time.perf_counter() - t0) * 1000.0
        timings["preprocessing_ms"].append(t_prep)

        # Step 6: GPU transfer
        t0 = time.perf_counter()
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        sync_cuda()
        t_trans = (time.perf_counter() - t0) * 1000.0
        timings["gpu_transfer_ms"].append(t_trans)

        in_len = inputs["input_ids"].shape[-1]

        # Step 7: Model prefill (first token generation)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_prefill = model.generate(**inputs, max_new_tokens=1, do_sample=False, use_cache=True)
        sync_cuda()
        t_prefill = (time.perf_counter() - t0) * 1000.0
        timings["model_prefill_ms"].append(t_prefill)

        # Step 8: Full autoregressive generation (64 tokens)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_tokens = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                repetition_penalty=1.0,
                num_beams=1,
                use_cache=True
            )
        sync_cuda()
        t_full_gen = (time.perf_counter() - t0) * 1000.0
        # Subsequent token generation time = full gen time - prefill time
        t_decoding = max(0.0, t_full_gen - t_prefill)
        timings["autoregressive_decoding_ms"].append(t_full_gen)

        # Step 9: Detokenize and normalize
        t0 = time.perf_counter()
        gen_toks = out_tokens[0][in_len:]
        raw_pred = processor.decode(gen_toks, skip_special_tokens=True).strip()
        norm_pred = normalize_caption(raw_pred)
        t_post = (time.perf_counter() - t0) * 1000.0
        timings["detokenize_postprocess_ms"].append(t_post)

        # Step 10: JSONL persistence
        t0 = time.perf_counter()
        line_item = {"sample_id": rec["sample_id"], "prediction": norm_pred}
        with open(dummy_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(line_item) + "\n")
        t_write = (time.perf_counter() - t0) * 1000.0
        timings["jsonl_disk_write_ms"].append(t_write)

        t_total = (time.perf_counter() - t_sample_start) * 1000.0
        timings["total_sample_ms"].append(t_total)

        print(f"Sample {idx+1}: I/O: {t_io:.1f}ms | Prep: {t_prep:.1f}ms | Prefill: {t_prefill:.1f}ms | Autoregressive (64 tok): {t_full_gen:.1f}ms | Post: {t_post:.1f}ms | Total: {t_total:.1f}ms")

    print("\n------------------------------------------------------------------")
    print(" STAGE LATENCY BREAKDOWN (MEAN OVER 5 SAMPLES)")
    print("------------------------------------------------------------------")
    print(f"1. Base Model Reload:          {t_base_load:.1f} ms (one-time setup)")
    print(f"2. PEFT Adapter Reload:        {t_peft_load:.1f} ms (one-time setup)")
    print("--- Per-Sample Latency ---")
    print(f"3. Image I/O from Disk:        {np.mean(timings['image_io_ms']):.2f} ms ({np.mean(timings['image_io_ms'])/np.mean(timings['total_sample_ms'])*100:.2f}%)")
    print(f"4. Image Preprocessing & Tok:  {np.mean(timings['preprocessing_ms']):.2f} ms ({np.mean(timings['preprocessing_ms'])/np.mean(timings['total_sample_ms'])*100:.2f}%)")
    print(f"5. Host->GPU Tensor Transfer:  {np.mean(timings['gpu_transfer_ms']):.2f} ms ({np.mean(timings['gpu_transfer_ms'])/np.mean(timings['total_sample_ms'])*100:.2f}%)")
    print(f"6. Model Prefill (Token 1):    {np.mean(timings['model_prefill_ms']):.2f} ms ({np.mean(timings['model_prefill_ms'])/np.mean(timings['total_sample_ms'])*100:.2f}%)")
    print(f"7. Autoregressive Gen (64t):   {np.mean(timings['autoregressive_decoding_ms']):.2f} ms ({np.mean(timings['autoregressive_decoding_ms'])/np.mean(timings['total_sample_ms'])*100:.2f}%)")
    print(f"8. Postprocess & Detokenize:   {np.mean(timings['detokenize_postprocess_ms']):.2f} ms ({np.mean(timings['detokenize_postprocess_ms'])/np.mean(timings['total_sample_ms'])*100:.2f}%)")
    print(f"9. JSONL Disk Persistence:     {np.mean(timings['jsonl_disk_write_ms']):.2f} ms ({np.mean(timings['jsonl_disk_write_ms'])/np.mean(timings['total_sample_ms'])*100:.2f}%)")
    print("------------------------------------------------------------------")
    print(f"TOTAL PER-SAMPLE MEAN:         {np.mean(timings['total_sample_ms']):.2f} ms (100.00%)")
    print("==================================================================")

    # Save profiler summary
    summary = {
        "base_model_load_ms": round(t_base_load, 2),
        "peft_adapter_load_ms": round(t_peft_load, 2),
        "per_sample_breakdown_ms": {
            "image_io": round(float(np.mean(timings["image_io_ms"])), 2),
            "preprocessing": round(float(np.mean(timings["preprocessing_ms"])), 2),
            "gpu_transfer": round(float(np.mean(timings["gpu_transfer_ms"])), 2),
            "model_prefill": round(float(np.mean(timings["model_prefill_ms"])), 2),
            "autoregressive_decoding_64tok": round(float(np.mean(timings["autoregressive_decoding_ms"])), 2),
            "postprocessing": round(float(np.mean(timings["detokenize_postprocess_ms"])), 2),
            "disk_writing": round(float(np.mean(timings["jsonl_disk_write_ms"])), 2),
            "total_per_sample": round(float(np.mean(timings["total_sample_ms"])), 2)
        }
    }
    with open("results/task_7_18B_profiler_breakdown.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Saved profiler report to: results/task_7_18B_profiler_breakdown.json")


if __name__ == "__main__":
    main()
