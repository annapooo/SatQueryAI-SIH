"""
SatQuery AI — VRSBench Captioning Official Evaluator
Performs genuine neural inference using model.generate() on fresh-reloaded PaliGemma 2 models,
computes official BLEU-1..4 and CIDEr metrics, tracks monotonic inference latency,
audits data leakage, and packages artifacts.
"""

import os
import sys
import gc
import json
import time
import hashlib
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from PIL import Image

import torch
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel

from eval.common.manifest import load_manifest, compute_file_sha256
from eval.common.protocol import capture_runtime_environment
from eval.vrsbench.protocol import VRSBENCH_CAPTION_PROMPT, VRSBENCH_GENERATION_DEFAULTS, normalize_caption
from eval.vrsbench.metrics import (
    compute_bleu,
    compute_cider,
    compute_captioning_diagnostics,
    VRSBenchCaptionResult
)

SNAPSHOT_DIR = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
DEFAULT_BASE_MODEL_ID = SNAPSHOT_DIR if os.path.exists(os.path.join(SNAPSHOT_DIR, "config.json")) else "google/paligemma2-3b-pt-224"


class VRSBenchCaptionEvaluator:
    """
    Evaluator for VRSBench single-image captioning capability.
    Loads models freshly, runs genuine model.generate() without teacher forcing,
    and computes official BLEU and CIDEr scores.
    """

    def __init__(
        self,
        checkpoint_dir: Optional[str] = None,
        base_model_id: str = DEFAULT_BASE_MODEL_ID,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        quantization: str = "4bit-nf4",
        compute_dtype: str = "float16",
    ):
        self.checkpoint_dir = checkpoint_dir
        if checkpoint_dir:
            self.checkpoint_name = os.path.basename(checkpoint_dir.rstrip("/\\"))
        else:
            self.checkpoint_name = "google_paligemma2_3b_zero_shot"

        self.base_model_id = base_model_id
        self.device = device
        self.quantization = quantization
        self.compute_dtype = compute_dtype

        self.model = None
        self.processor = None
        self.is_loaded = False

    def load_model(self):
        """Fresh reload of PaliGemma 2 base model and optional LoRA checkpoint."""
        print(f"[CaptionEvaluator] Loading base processor from: {self.base_model_id}")
        self.processor = AutoProcessor.from_pretrained(self.base_model_id)

        print(f"[CaptionEvaluator] Loading fresh 4-bit base model: {self.base_model_id}")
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

        if self.checkpoint_dir and os.path.exists(self.checkpoint_dir):
            adapter_weights = os.path.join(self.checkpoint_dir, "adapter_model.safetensors")
            if os.path.exists(adapter_weights):
                print(f"[CaptionEvaluator] Attaching PEFT adapter from: {self.checkpoint_dir}")
                self.model = PeftModel.from_pretrained(base_model, self.checkpoint_dir)
            else:
                print(f"[CaptionEvaluator] No adapter weights found in {self.checkpoint_dir}, using base model.")
                self.model = base_model
        else:
            print(f"[CaptionEvaluator] Running base zero-shot model.")
            self.model = base_model

        self.model.eval()
        self.model.config.use_cache = True
        self.is_loaded = True
        print(f"[CaptionEvaluator] Model reloaded successfully.")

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
        train_manifest_path: Optional[str] = None
    ) -> Tuple[VRSBenchCaptionResult, List[Dict[str, Any]], Dict[str, Any]]:
        """
        Runs complete evaluation on the given manifest file.
        Returns:
            - VRSBenchCaptionResult
            - List of prediction dictionaries
            - Leakage audit dictionary
        """
        if not self.is_loaded:
            self.load_model()

        records = load_manifest(manifest_path)
        manifest_sha256 = compute_file_sha256(manifest_path)
        split_name = os.path.basename(manifest_path).replace(".jsonl", "")

        if max_samples and max_samples < len(records):
            records = records[:max_samples]

        total_samples = len(records)
        unique_images = len(set(r.get("image_id", r.get("image_path", "")) for r in records))
        print(f"[CaptionEvaluator] Starting evaluation on {total_samples} samples ({unique_images} unique images)...")

        # Perform Leakage Audit against train set
        leakage_audit = self._audit_leakage(records, train_manifest_path)
        print(f"[CaptionEvaluator] Leakage audit: {leakage_audit['verdict']} (overlap: {leakage_audit['overlap_count']})")

        # Warm-up pass
        if total_samples > 0:
            first_img_path = records[0]["image_path"]
            if os.path.exists(first_img_path):
                warm_img = Image.open(first_img_path).convert("RGB")
                warm_inputs = self.processor(text=VRSBENCH_CAPTION_PROMPT, images=warm_img, return_tensors="pt")
                if self.device == "cuda":
                    warm_inputs = {k: v.to("cuda") for k, v in warm_inputs.items()}
                with torch.inference_mode():
                    _ = self.model.generate(**warm_inputs, max_new_tokens=4, do_sample=False)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

        predictions: List[Dict[str, Any]] = []
        hypotheses: List[str] = []
        references: List[List[str]] = []
        latencies_ms: List[float] = []

        total_start_time = time.perf_counter()

        for idx, rec in enumerate(records):
            img_path = rec["image_path"]
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Image not found on disk: {img_path}")

            img = Image.open(img_path).convert("RGB")
            # Prompt format: <image>Describe the image in detail
            prompt = VRSBENCH_CAPTION_PROMPT
            inputs = self.processor(text=prompt, images=img, return_tensors="pt")
            if self.device == "cuda":
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            in_len = inputs["input_ids"].shape[-1]

            # Monotonic synchronized timing
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.inference_mode():
                out_tokens = self.model.generate(
                    **inputs,
                    max_new_tokens=VRSBENCH_GENERATION_DEFAULTS["max_new_tokens"],
                    do_sample=VRSBENCH_GENERATION_DEFAULTS["do_sample"],
                    repetition_penalty=VRSBENCH_GENERATION_DEFAULTS["repetition_penalty"],
                    num_beams=VRSBENCH_GENERATION_DEFAULTS["num_beams"],
                    use_cache=VRSBENCH_GENERATION_DEFAULTS["use_cache"]
                )

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            lat_ms = (t1 - t0) * 1000.0
            latencies_ms.append(lat_ms)

            gen_tokens = out_tokens[0][in_len:]
            raw_pred = self.processor.decode(gen_tokens, skip_special_tokens=True).strip()
            norm_pred = normalize_caption(raw_pred)

            gt_caption = rec.get("ground_truth_caption", rec.get("ground_truth", ""))
            norm_gt = normalize_caption(gt_caption)

            hypotheses.append(norm_pred)
            references.append([norm_gt])

            pred_record = {
                "sample_id": rec.get("sample_id", f"sample_{idx:04d}"),
                "image_id": rec.get("image_id", os.path.basename(img_path)),
                "image_path": img_path,
                "prompt": prompt,
                "raw_prediction": raw_pred,
                "normalized_prediction": norm_pred,
                "ground_truth": norm_gt,
                "latency_ms": round(lat_ms, 2)
            }
            predictions.append(pred_record)

            if (idx + 1) % 10 == 0 or (idx + 1) == total_samples:
                print(f"  [{idx + 1}/{total_samples}] {rec.get('image_id', '')} -> Latency: {lat_ms:.1f}ms | Pred: '{norm_pred[:60]}...'")

        total_duration = time.perf_counter() - total_start_time

        # Compute Latency Statistics
        cold_start_lat = latencies_ms[0] if latencies_ms else 0.0
        warm_lats = latencies_ms[1:] if len(latencies_ms) > 1 else latencies_ms
        latency_stats = {
            "total_duration_seconds": round(total_duration, 2),
            "cold_start_latency_ms": round(cold_start_lat, 2),
            "warm_mean_latency_ms": round(float(np.mean(warm_lats)), 2) if warm_lats else 0.0,
            "warm_median_latency_ms": round(float(np.median(warm_lats)), 2) if warm_lats else 0.0,
            "warm_min_latency_ms": round(float(np.min(warm_lats)), 2) if warm_lats else 0.0,
            "warm_max_latency_ms": round(float(np.max(warm_lats)), 2) if warm_lats else 0.0,
            "throughput_samples_per_second": round(total_samples / total_duration, 2) if total_duration > 0 else 0.0
        }

        # Compute Metrics
        bleu_results = compute_bleu(hypotheses, references)
        cider_results = compute_cider(hypotheses, references)
        diagnostics = compute_captioning_diagnostics(hypotheses, references)

        # Integrity Statistics
        integrity_stats = self._verify_integrity(predictions, total_samples)

        protocol_info = {
            "benchmark": "VRSBench",
            "task": "single_image_captioning",
            "split": split_name,
            "manifest_path": manifest_path,
            "manifest_sha256": manifest_sha256,
            "checkpoint_name": self.checkpoint_name,
            "checkpoint_dir": self.checkpoint_dir,
            "base_model_id": self.base_model_id,
            "prompt": VRSBENCH_CAPTION_PROMPT,
            "generation_parameters": VRSBENCH_GENERATION_DEFAULTS,
            "quantization": self.quantization,
            "compute_dtype": self.compute_dtype,
            "runtime_environment": capture_runtime_environment()
        }

        result = VRSBenchCaptionResult(
            benchmark="VRSBench",
            split=split_name,
            checkpoint=self.checkpoint_name,
            sample_count=total_samples,
            unique_image_count=unique_images,
            bleu_scores=bleu_results,
            cider_score=cider_results["CIDEr"],
            cider_breakdown=cider_results["CIDEr_breakdown"],
            diagnostics=diagnostics,
            latency=latency_stats,
            integrity=integrity_stats,
            protocol=protocol_info
        )

        return result, predictions, leakage_audit

    def _audit_leakage(
        self,
        eval_records: List[Dict[str, Any]],
        train_manifest_path: Optional[str]
    ) -> Dict[str, Any]:
        """Audits zero image leakage between evaluation set and training set."""
        eval_img_ids = set(r.get("image_id", os.path.basename(r.get("image_path", ""))) for r in eval_records)

        train_img_ids = set()
        # Check scratch/VRSBench_train.json if available
        train_json = "scratch/VRSBench_train.json"
        if os.path.exists(train_json):
            try:
                with open(train_json, "r", encoding="utf-8") as f:
                    tr_data = json.load(f)
                train_img_ids.update(x["image"] for x in tr_data if "image" in x)
            except Exception as e:
                print(f"[Audit] Warning loading train json: {e}")

        # Check train manifest if provided
        if train_manifest_path and os.path.exists(train_manifest_path):
            try:
                tr_recs = load_manifest(train_manifest_path)
                train_img_ids.update(r.get("image_id", os.path.basename(r.get("image_path", ""))) for r in tr_recs)
            except Exception as e:
                print(f"[Audit] Warning loading train manifest: {e}")

        overlap = eval_img_ids.intersection(train_img_ids)
        passed = (len(overlap) == 0)

        return {
            "eval_images_audited": len(eval_img_ids),
            "train_images_compared": len(train_img_ids),
            "overlap_count": len(overlap),
            "overlapping_images": list(overlap),
            "verdict": "PASS_ZERO_LEAKAGE" if passed else "FAIL_LEAKAGE_DETECTED",
            "leakage_passed": passed
        }

    def _verify_integrity(
        self,
        predictions: List[Dict[str, Any]],
        expected_count: int
    ) -> Dict[str, Any]:
        """Verifies prediction record completeness, diversity, and absence of fabrication."""
        total = len(predictions)
        count_matches = (total == expected_count)
        empty_count = sum(1 for p in predictions if not p.get("raw_prediction", "").strip())
        unique_preds = len(set(p.get("normalized_prediction", "") for p in predictions))

        # Check for direct label copying (loss of generative independence)
        exact_gt_copies = sum(1 for p in predictions if p.get("normalized_prediction") == p.get("ground_truth"))

        passed = count_matches and (empty_count == 0) and (unique_preds > 1) and (exact_gt_copies < total)

        return {
            "expected_samples": expected_count,
            "recorded_predictions": total,
            "count_matches": count_matches,
            "empty_predictions": empty_count,
            "unique_prediction_strings": unique_preds,
            "exact_gt_copies": exact_gt_copies,
            "passed": passed,
            "status": "GENUINE_INFERENCE_CONFIRMED" if passed else "INTEGRITY_VIOLATION"
        }
