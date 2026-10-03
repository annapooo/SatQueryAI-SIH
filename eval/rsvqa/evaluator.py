"""
SatQuery AI — RSVQA Official Evaluator
Performs genuine neural inference on fresh-reloaded PaliGemma 2 + LoRA checkpoint.
"""

import os
import sys
import gc
import json
import time
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from PIL import Image

import torch
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel

from eval.common.manifest import ManifestAuditor, load_manifest, compute_file_sha256
from eval.common.metrics import compute_vqa_metrics, BenchmarkResult
from eval.common.integrity import verify_inference_integrity, recompute_metrics_independently
from eval.common.protocol import EvaluationProtocol, capture_runtime_environment
from eval.rsvqa.metrics import normalize_rsvqa_answer
from eval.rsvqa.protocol import RSVQA_PROMPT_TEMPLATE, RSVQA_GENERATION_DEFAULTS


SNAPSHOT_DIR = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
DEFAULT_BASE_MODEL_ID = SNAPSHOT_DIR if os.path.exists(os.path.join(SNAPSHOT_DIR, "config.json")) else "google/paligemma2-3b-pt-224"


class RSVQAOfficialEvaluator:
    """
    Official benchmark evaluator for RSVQA models.
    Loads a checkpoint freshly from disk, performs genuine neural inference,
    measures monotonic latency, verifies leakage, and packages artifacts.
    """

    def __init__(
        self,
        checkpoint_dir: str = "outputs/checkpoints/qlora_rsvqa_bigearthnet_pre_adapted_v1",
        base_model_id: str = DEFAULT_BASE_MODEL_ID,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        quantization: str = "4bit-nf4",
        compute_dtype: str = "float16",
    ):
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_name = os.path.basename(checkpoint_dir.rstrip("/\\"))
        self.base_model_id = base_model_id
        self.device = device
        self.quantization = quantization
        self.compute_dtype = compute_dtype

        self.model = None
        self.processor = None
        self.is_loaded = False

    def load_model(self):
        """Perform clean fresh reload of base PaliGemma 2 and PEFT adapter."""
        if not os.path.exists(self.checkpoint_dir):
            raise FileNotFoundError(f"Checkpoint directory not found: {self.checkpoint_dir}")

        adapter_weights = os.path.join(self.checkpoint_dir, "adapter_model.safetensors")
        if not os.path.exists(adapter_weights):
            raise FileNotFoundError(f"Adapter weights missing: {adapter_weights}")

        print(f"[Evaluator] Reloading processor from: {self.checkpoint_dir}")
        self.processor = AutoProcessor.from_pretrained(self.checkpoint_dir)

        print(f"[Evaluator] Loading fresh 4-bit base model: {self.base_model_id}")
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

        print(f"[Evaluator] Loading PEFT adapter from: {self.checkpoint_dir}")
        self.model = PeftModel.from_pretrained(base_model, self.checkpoint_dir)
        self.model.eval()
        self.model.config.use_cache = True

        self.is_loaded = True
        print(f"[Evaluator] Fresh model and adapter reloaded successfully.")

    def unload_model(self):
        """Unload model from GPU memory."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        self.is_loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def evaluate_manifest(
        self,
        manifest_path: str,
        max_samples: Optional[int] = None,
        progress_callback = None
    ) -> Tuple[BenchmarkResult, List[Dict[str, Any]], Dict[str, Any]]:
        """
        Runs complete evaluation on the given manifest.
        Returns (BenchmarkResult, predictions_list, leakage_audit_dict).
        """
        if not self.is_loaded:
            self.load_model()

        # 1. Audit Data Leakage First
        print(f"[Evaluator] Performing data leakage audit for manifest: {manifest_path}...")
        auditor = ManifestAuditor(eval_manifest_path=manifest_path)
        leakage_audit = auditor.audit_leakage()

        if not leakage_audit["leakage_free"]:
            print(f"[WARNING] Leakage audit failed: {leakage_audit['verdict']}")
        else:
            print(f"[Evaluator] Zero data leakage verified: {leakage_audit['verdict']}")

        records = auditor.eval_records
        if max_samples is not None and max_samples < len(records):
            records = records[:max_samples]

        total_samples = len(records)
        print(f"[Evaluator] Commencing genuine neural inference on {total_samples} samples...")

        # 2. Pre-cache unique images to memory to avoid I/O bottlenecks
        unique_image_paths = list(set(r.get("image_path", r.get("image", "")) for r in records))
        print(f"[Evaluator] Pre-caching {len(unique_image_paths)} unique images into memory...")
        image_cache: Dict[str, Image.Image] = {}
        for p in unique_image_paths:
            if os.path.exists(p):
                with Image.open(p) as img:
                    image_cache[p] = img.convert("RGB")
            else:
                raise FileNotFoundError(f"Required image not found on disk: {p}")

        predictions: List[Dict[str, Any]] = []
        latencies: List[float] = []

        max_new_tokens = RSVQA_GENERATION_DEFAULTS["max_new_tokens"]
        do_sample = RSVQA_GENERATION_DEFAULTS["do_sample"]
        repetition_penalty = RSVQA_GENERATION_DEFAULTS["repetition_penalty"]

        start_time_all = time.perf_counter()

        for idx, rec in enumerate(records):
            q = rec["question"]
            raw_gt = rec.get("normalized_answer", rec.get("original_answer", rec.get("answer", "")))
            gt = normalize_rsvqa_answer(raw_gt)
            q_type = rec.get("question_type", rec.get("type", "unknown"))
            img_path = rec.get("image_path", rec.get("image", ""))
            sample_id = rec.get("sample_id", rec.get("id", f"sample_{idx}"))

            pil_img = image_cache[img_path]
            prompt = RSVQA_PROMPT_TEMPLATE.format(question=q)

            inputs = self.processor(text=prompt, images=pil_img, return_tensors="pt")
            if self.device == "cuda":
                inputs = inputs.to("cuda")
            in_len = inputs["input_ids"].shape[-1]

            # Monotonic timing with CUDA synchronization
            if self.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.inference_mode():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    repetition_penalty=repetition_penalty,
                )

            if self.device == "cuda":
                torch.cuda.synchronize()
            sample_latency_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(sample_latency_ms)

            # Decode generated answer
            raw_pred = self.processor.decode(out[0][in_len:], skip_special_tokens=True).strip()
            norm_pred = normalize_rsvqa_answer(raw_pred)
            is_correct = (norm_pred == gt)

            pred_record = {
                "sample_index": idx,
                "sample_id": sample_id,
                "image_path": img_path,
                "image_sha256": auditor.extract_image_hashes([rec]).get(img_path, ""),
                "prompt": prompt,
                "question": q,
                "question_type": q_type,
                "raw_prediction": raw_pred,
                "normalized_prediction": norm_pred,
                "ground_truth": gt,
                "is_correct": is_correct,
                "latency_ms": round(sample_latency_ms, 2)
            }
            predictions.append(pred_record)

            if progress_callback:
                progress_callback(idx + 1, total_samples, pred_record)
            elif (idx + 1) % 25 == 0 or (idx + 1) == total_samples:
                elapsed_sec = time.perf_counter() - start_time_all
                rate = (idx + 1) / elapsed_sec if elapsed_sec > 0 else 0
                print(f"[Evaluator] Progress: {idx + 1}/{total_samples} samples ({((idx+1)/total_samples)*100:.1f}%) | Speed: {rate:.2f} samples/s | Current correct: {sum(1 for p in predictions if p['is_correct'])}")

        total_elapsed_sec = time.perf_counter() - start_time_all

        # 3. Latency Statistics
        cold_start_ms = latencies[0] if latencies else 0.0
        warm_latencies = latencies[1:] if len(latencies) > 1 else latencies
        latency_stats = {
            "total_inference_time_sec": round(total_elapsed_sec, 2),
            "cold_start_latency_ms": round(cold_start_ms, 2),
            "warm_median_latency_ms": round(float(np.median(warm_latencies)), 2) if warm_latencies else 0.0,
            "warm_mean_latency_ms": round(float(np.mean(warm_latencies)), 2) if warm_latencies else 0.0,
            "min_latency_ms": round(float(np.min(latencies)), 2) if latencies else 0.0,
            "max_latency_ms": round(float(np.max(latencies)), 2) if latencies else 0.0,
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
            "measured_samples": len(latencies)
        }

        # 4. Inference Integrity
        integrity_stats = verify_inference_integrity(
            predictions=predictions,
            expected_sample_count=total_samples,
            manifest_samples=records
        )

        # 5. Protocol Metadata
        protocol = EvaluationProtocol(
            benchmark="RSVQA",
            split=os.path.basename(manifest_path).replace(".jsonl", ""),
            checkpoint_name=self.checkpoint_name,
            checkpoint_dir=self.checkpoint_dir,
            base_model_id=self.base_model_id,
            prompt_template=RSVQA_PROMPT_TEMPLATE,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            repetition_penalty=repetition_penalty,
            quantization=self.quantization,
            compute_dtype=self.compute_dtype,
            manifest_path=manifest_path,
            manifest_sha256=auditor.eval_sha256,
            sample_count=total_samples,
            unique_image_count=len(unique_image_paths)
        )

        # 6. Metric Computation
        result = compute_vqa_metrics(
            predictions=predictions,
            benchmark_name="RSVQA",
            split_name=os.path.basename(manifest_path).replace(".jsonl", ""),
            checkpoint_name=self.checkpoint_name,
            latency_stats=latency_stats,
            integrity_stats=integrity_stats,
            protocol_info=protocol.to_dict(),
            unique_images=len(unique_image_paths)
        )

        return result, predictions, leakage_audit
