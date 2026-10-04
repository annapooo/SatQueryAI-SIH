"""
SatQuery AI — VRSBench Visual Grounding Evaluator
Task 7.19 — Text-Guided Grounding

Implements rigorous, authentic neural evaluation for VRSBench text-guided grounding:
1. Freshly instantiates PaliGemma 2 base model + QLoRA grounding adapter.
2. Formulates canonical referring prompts from official queries.
3. Performs authentic GPU inference with deterministic decoding (do_sample=False).
4. Parses predicted bounding box tokens into normalized [0-100] coordinates.
5. Computes official VRSBench discrete IoU, Accuracy@0.5, and Accuracy@0.7.
6. Measures exact inference latency using CUDA synchronization events.
"""

import os
import sys
import gc
import json
import time
import numpy as np
from PIL import Image
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath("."))
from eval.common.manifest import load_manifest, compute_file_sha256
from eval.common.protocol import capture_runtime_environment
from eval.vrsbench.grounding_protocol import (
    build_grounding_prompt,
    parse_grounding_box,
    format_grounding_box,
    compute_iou,
    compute_grounding_metrics,
    VRSBENCH_GROUNDING_GENERATION_DEFAULTS
)

SNAPSHOT_DIR = r"C:\Users\praga\OneDrive\Desktop\SIH2026\SatQueryAI-SIH\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
ALT_SNAPSHOT = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
BASE_MODEL_ID = SNAPSHOT_DIR if os.path.exists(os.path.join(SNAPSHOT_DIR, "config.json")) else ALT_SNAPSHOT


class VRSBenchGroundingEvaluator:
    """
    Evaluator for VRSBench Visual Grounding.
    Loads adapter checkpoint, iterates over manifest, computes IoU and Accuracy@0.5.
    """

    def __init__(
        self,
        checkpoint_dir: str = "outputs/checkpoints/qlora_vrsbench_grounding_v1",
        base_model_id: str = BASE_MODEL_ID,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        generation_config: Optional[Dict[str, Any]] = None
    ):
        self.checkpoint_dir = checkpoint_dir
        self.base_model_id = base_model_id
        self.device = device
        self.generation_config = generation_config or VRSBENCH_GROUNDING_GENERATION_DEFAULTS

        print(f"[GroundingEvaluator] Initializing with checkpoint: {self.checkpoint_dir}")
        print(f"[GroundingEvaluator] Base model: {self.base_model_id}")
        print(f"[GroundingEvaluator] Device: {self.device}")

        # 1. Load Processor
        processor_path = self.checkpoint_dir if os.path.exists(os.path.join(self.checkpoint_dir, "preprocessor_config.json")) else self.base_model_id
        self.processor = AutoProcessor.from_pretrained(processor_path)

        # 2. Load 4-bit Base Model
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )

        base_model = PaliGemmaForConditionalGeneration.from_pretrained(
            self.base_model_id,
            quantization_config=bnb_config,
            device_map={"": 0} if self.device == "cuda" else None,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        )

        # 3. Attach LoRA Adapter
        if os.path.exists(os.path.join(self.checkpoint_dir, "adapter_config.json")):
            print(f"[GroundingEvaluator] Loading PeftModel adapter from {self.checkpoint_dir}...")
            self.model = PeftModel.from_pretrained(base_model, self.checkpoint_dir)
        else:
            print(f"[GroundingEvaluator] No adapter config found at {self.checkpoint_dir}. Using base model zero-shot.")
            self.model = base_model

        self.model.eval()

    def evaluate_sample(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Runs inference and evaluates a single grounding sample."""
        image_path = record["image_path"]
        query = record["query"]
        gt_box = record["ground_truth_box"]

        image = Image.open(image_path).convert("RGB")
        prompt = build_grounding_prompt(query)

        inputs = self.processor(text=prompt, images=image, return_tensors="pt").to(self.device)
        input_len = inputs["input_ids"].shape[1]

        # CUDA Timing
        use_cuda = self.device == "cuda" and torch.cuda.is_available()
        if use_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start_event.record()
        else:
            t_start = time.perf_counter()

        with torch.no_grad():
            output_tokens = self.model.generate(
                **inputs,
                max_new_tokens=self.generation_config.get("max_new_tokens", 24),
                do_sample=self.generation_config.get("do_sample", False),
                num_beams=self.generation_config.get("num_beams", 1),
                repetition_penalty=self.generation_config.get("repetition_penalty", 1.0),
                use_cache=self.generation_config.get("use_cache", True)
            )

        if use_cuda:
            end_event.record()
            torch.cuda.synchronize()
            latency_ms = start_event.elapsed_time(end_event)
        else:
            latency_ms = (time.perf_counter() - t_start) * 1000.0

        generated_ids = output_tokens[0][input_len:]
        raw_pred = self.processor.decode(generated_ids, skip_special_tokens=False).strip()
        clean_pred = self.processor.decode(generated_ids, skip_special_tokens=True).strip()

        # Parse box
        pred_box = parse_grounding_box(raw_pred)
        iou = compute_iou(pred_box, gt_box) if pred_box is not None else 0.0

        return {
            "sample_id": record["sample_id"],
            "image_id": record["image_id"],
            "image_path": image_path,
            "query": query,
            "prompt": prompt,
            "ground_truth_raw": record.get("ground_truth_raw", format_grounding_box(gt_box)),
            "ground_truth_box": gt_box,
            "predicted_raw": raw_pred,
            "predicted_clean": clean_pred,
            "predicted_box": pred_box,
            "is_valid_box": pred_box is not None,
            "iou": round(iou, 4),
            "accuracy_at_0_5": bool(iou >= 0.5),
            "accuracy_at_0_7": bool(iou >= 0.7),
            "latency_ms": round(latency_ms, 2)
        }

    def evaluate_manifest(
        self,
        manifest_path: str,
        max_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        """Evaluates an entire manifest."""
        records = load_manifest(manifest_path)
        if max_samples is not None:
            records = records[:max_samples]

        print(f"[GroundingEvaluator] Evaluating {len(records)} samples from {manifest_path}...")
        start_wall_time = time.time()
        predictions = []

        for idx, rec in enumerate(records):
            pred_item = self.evaluate_sample(rec)
            predictions.append(pred_item)
            if (idx + 1) % 10 == 0 or idx == 0 or (idx + 1) == len(records):
                print(f"  Sample {idx+1:03d}/{len(records):03d} | IoU: {pred_item['iou']:.4f} | Box: {pred_item['predicted_box']} | Latency: {pred_item['latency_ms']:.1f}ms")

        total_wall_sec = time.time() - start_wall_time
        metrics = compute_grounding_metrics(predictions)

        latencies = [p["latency_ms"] for p in predictions]
        cold_start = latencies[0] if latencies else 0.0
        warm_lats = latencies[1:] if len(latencies) > 1 else latencies

        timing_summary = {
            "total_wall_seconds": round(total_wall_sec, 2),
            "samples_per_second": round(len(records) / total_wall_sec, 2) if total_wall_sec > 0 else 0.0,
            "cold_start_latency_ms": round(cold_start, 2),
            "warm_median_latency_ms": round(float(np.median(warm_lats)), 2) if warm_lats else round(cold_start, 2),
            "warm_mean_latency_ms": round(float(np.mean(warm_lats)), 2) if warm_lats else round(cold_start, 2),
            "min_latency_ms": round(float(np.min(latencies)), 2) if latencies else 0.0,
            "max_latency_ms": round(float(np.max(latencies)), 2) if latencies else 0.0
        }

        # Unique images count
        unique_imgs = len(set(r["image_id"] for r in records))

        return {
            "task": "Task 7.19 — VRSBench Single-Image Text-Guided Grounding",
            "benchmark": "VRSBench",
            "manifest_path": manifest_path,
            "checkpoint_dir": self.checkpoint_dir,
            "base_model": self.base_model_id,
            "total_samples": len(records),
            "unique_images": unique_imgs,
            "metrics": metrics,
            "timing": timing_summary,
            "predictions": predictions,
            "runtime_environment": capture_runtime_environment()
        }
