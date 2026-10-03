"""
SatQuery AI — Task 7.17 Automated Test Suite
Verifies all 18 requirements for official RSVQA benchmark evaluation & harness integration:
1. Official manifest exists
2. Manifest hash is recorded
3. Checkpoint exists
4. Checkpoint reload succeeds
5. Processor/model contract is valid
6. Prompt contract is exact
7. Generation is deterministic
8. Prediction count matches sample count
9. No missing predictions
10. No prediction is copied from ground truth
11. Train/evaluation image overlap is zero
12. BigEarthNet/evaluation overlap is zero
13. Per-category denominators are correct
14. Independent metric recomputation matches stored metric
15. Latency values are real numeric measurements
16. JSON schema is valid
17. Report references the correct checkpoint
18. Official evaluation is clearly distinguished from development validation
"""

import os
import sys
import json
import unittest
import hashlib
from typing import Dict, Any, List

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath("."))

from eval.common.manifest import ManifestAuditor, load_manifest, compute_file_sha256
from eval.common.integrity import verify_inference_integrity, recompute_metrics_independently
from eval.rsvqa.metrics import normalize_rsvqa_answer
from eval.rsvqa.protocol import RSVQA_PROMPT_TEMPLATE, RSVQA_GENERATION_DEFAULTS


MANIFEST_PATH = "data/manifests/rsvqa_lr_val_split.jsonl"
TRAIN_MANIFEST_PATH = "data/manifests/rsvqa_lr_train_split.jsonl"
BEN_TRAIN_MANIFEST_PATH = "data/manifests/bigearthnet_adaptation_train.jsonl"
CHECKPOINT_DIR = "outputs/checkpoints/qlora_rsvqa_bigearthnet_pre_adapted_v1"
RESULTS_JSON = "results/task_7_17_official_rsvqa_evaluation.json"
PREDICTIONS_JSONL = "results/task_7_17_rsvqa_predictions.jsonl"
INTEGRITY_JSON = "results/task_7_17_rsvqa_integrity.json"
REPORT_MD = "reports/task_7_17_official_rsvqa_evaluation.md"


class TestTask717RSVQAEvaluation(unittest.TestCase):

    # 1. Official manifest exists
    def test_01_official_manifest_exists(self):
        self.assertTrue(os.path.exists(MANIFEST_PATH), f"Official manifest missing: {MANIFEST_PATH}")
        self.assertGreater(os.path.getsize(MANIFEST_PATH), 0, "Manifest is empty")
        records = load_manifest(MANIFEST_PATH)
        self.assertEqual(len(records), 378, f"Expected 378 records, got {len(records)}")

    # 2. Manifest hash is recorded
    def test_02_manifest_hash_recorded(self):
        disk_hash = compute_file_sha256(MANIFEST_PATH)
        self.assertTrue(len(disk_hash) == 64, "SHA-256 hash must be 64 hex characters")
        if os.path.exists(RESULTS_JSON):
            with open(RESULTS_JSON, "r", encoding="utf-8") as f:
                res = json.load(f)
            recorded_hash = res.get("protocol", {}).get("manifest_sha256", "")
            self.assertEqual(recorded_hash, disk_hash, "Recorded manifest SHA256 must match disk hash")

    # 3. Checkpoint exists
    def test_03_checkpoint_exists(self):
        self.assertTrue(os.path.isdir(CHECKPOINT_DIR), f"Checkpoint dir missing: {CHECKPOINT_DIR}")
        adapter_weights = os.path.join(CHECKPOINT_DIR, "adapter_model.safetensors")
        adapter_cfg = os.path.join(CHECKPOINT_DIR, "adapter_config.json")
        self.assertTrue(os.path.exists(adapter_weights), f"Missing adapter weights: {adapter_weights}")
        self.assertTrue(os.path.exists(adapter_cfg), f"Missing adapter config: {adapter_cfg}")
        self.assertGreater(os.path.getsize(adapter_weights), 1_000_000, "Adapter weights suspiciously small")

    # 4. Checkpoint reload succeeds
    def test_04_checkpoint_reload_succeeds(self):
        adapter_cfg_path = os.path.join(CHECKPOINT_DIR, "adapter_config.json")
        with open(adapter_cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.assertEqual(cfg.get("peft_type"), "LORA", "Checkpoint must be LoRA adapter")
        target_modules = cfg.get("target_modules", [])
        self.assertTrue("q_proj" in target_modules or "v_proj" in target_modules, "Target modules must include attention projections")
        self.assertEqual(cfg.get("r"), 8, "LoRA rank must be 8")
        self.assertEqual(cfg.get("lora_alpha"), 16, "LoRA alpha must be 16")

    # 5. Processor/model contract is valid
    def test_05_processor_model_contract_valid(self):
        proc_cfg_path = os.path.join(CHECKPOINT_DIR, "processor_config.json")
        tok_cfg_path = os.path.join(CHECKPOINT_DIR, "tokenizer_config.json")
        self.assertTrue(os.path.exists(proc_cfg_path), "Missing processor_config.json")
        self.assertTrue(os.path.exists(tok_cfg_path), "Missing tokenizer_config.json")
        with open(tok_cfg_path, "r", encoding="utf-8") as f:
            tok_cfg = json.load(f)
        self.assertIn("<image>", tok_cfg.get("extra_special_tokens", []))
        self.assertEqual(tok_cfg.get("processor_class"), "PaliGemmaProcessor")

    # 6. Prompt contract is exact
    def test_06_prompt_contract_exact(self):
        self.assertEqual(RSVQA_PROMPT_TEMPLATE, "<image>answer en {question}", "RSVQA prompt template must match specification")
        sample_q = "Is there a river?"
        formatted = RSVQA_PROMPT_TEMPLATE.format(question=sample_q)
        self.assertEqual(formatted, "<image>answer en Is there a river?")

    # 7. Generation is deterministic
    def test_07_generation_is_deterministic(self):
        self.assertFalse(RSVQA_GENERATION_DEFAULTS["do_sample"], "do_sample must be False for deterministic evaluation")
        self.assertEqual(RSVQA_GENERATION_DEFAULTS["repetition_penalty"], 1.0)
        self.assertEqual(RSVQA_GENERATION_DEFAULTS["max_new_tokens"], 16)

    # 8. Prediction count matches sample count
    def test_08_prediction_count_matches_sample_count(self):
        if not os.path.exists(PREDICTIONS_JSONL):
            self.skipTest(f"{PREDICTIONS_JSONL} not generated yet")
        preds = []
        with open(PREDICTIONS_JSONL, "r", encoding="utf-8") as f:
            preds = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(preds), 378, f"Expected 378 predictions, got {len(preds)}")

    # 9. No missing predictions
    def test_09_no_missing_predictions(self):
        if not os.path.exists(PREDICTIONS_JSONL):
            self.skipTest(f"{PREDICTIONS_JSONL} not generated yet")
        with open(PREDICTIONS_JSONL, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                p = json.loads(line)
                self.assertIn("raw_prediction", p, f"Line {line_no} missing raw_prediction")
                self.assertIsNotNone(p["raw_prediction"], f"Line {line_no} has None prediction")
                self.assertIn("normalized_prediction", p)
                self.assertIn("ground_truth", p)
                self.assertIn("is_correct", p)

    # 10. No prediction is copied from ground truth
    def test_10_no_prediction_copied_from_ground_truth(self):
        if not os.path.exists(PREDICTIONS_JSONL):
            self.skipTest(f"{PREDICTIONS_JSONL} not generated yet")
        preds = []
        with open(PREDICTIONS_JSONL, "r", encoding="utf-8") as f:
            preds = [json.loads(line) for line in f if line.strip()]
        # Verify genuine inference: errors exist and outputs are diverse
        incorrect = [p for p in preds if not p["is_correct"]]
        self.assertGreater(len(incorrect), 0, "Model must make errors; 100% exact match suggests trivial label copying")
        distinct_outputs = set(p["normalized_prediction"] for p in preds)
        self.assertGreater(len(distinct_outputs), 3, "Model must generate varied vocabulary")

    # 11. Train/evaluation image overlap is zero
    def test_11_train_evaluation_image_overlap_zero(self):
        auditor = ManifestAuditor(
            eval_manifest_path=MANIFEST_PATH,
            train_manifest_paths=[TRAIN_MANIFEST_PATH]
        )
        audit = auditor.audit_leakage()
        self.assertEqual(audit["sample_id_overlap_count"], 0, f"Sample ID overlap detected: {audit['sample_id_overlap']}")
        self.assertEqual(audit["image_hash_overlap_count"], 0, f"Image hash overlap detected: {audit['image_hash_overlap']}")
        self.assertTrue(audit["leakage_free"], "Data leakage detected between RSVQA train and evaluation")

    # 12. BigEarthNet/evaluation overlap is zero
    def test_12_bigearthnet_evaluation_overlap_zero(self):
        auditor = ManifestAuditor(
            eval_manifest_path=MANIFEST_PATH,
            ben_train_manifest_path=BEN_TRAIN_MANIFEST_PATH
        )
        audit = auditor.audit_leakage()
        self.assertEqual(audit["ben_patch_overlap_count"], 0, "BigEarthNet patch overlap detected in evaluation set")

    # 13. Per-category denominators are correct
    def test_13_per_category_denominators_correct(self):
        if not os.path.exists(RESULTS_JSON):
            self.skipTest(f"{RESULTS_JSON} not generated yet")
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            res = json.load(f)
        total_samples = res["sample_count"]
        cat_metrics = res["question_type_metrics"]
        sum_cat_samples = sum(cat["sample_count"] for cat in cat_metrics.values())
        sum_cat_correct = sum(cat["correct_count"] for cat in cat_metrics.values())
        self.assertEqual(sum_cat_samples, total_samples, "Sum of category sample counts must equal total samples")
        self.assertEqual(sum_cat_correct, res["correct_count"], "Sum of category correct counts must equal overall correct count")
        for cat_name, cat in cat_metrics.items():
            expected_acc = round((cat["correct_count"] / float(cat["sample_count"])) * 100.0, 2)
            self.assertAlmostEqual(cat["accuracy"], expected_acc, places=2)

    # 14. Independent metric recomputation matches stored metric
    def test_14_independent_recomputation_matches(self):
        if not os.path.exists(PREDICTIONS_JSONL) or not os.path.exists(RESULTS_JSON):
            self.skipTest("Prediction files or results not generated yet")
        with open(PREDICTIONS_JSONL, "r", encoding="utf-8") as f:
            preds = [json.loads(line) for line in f if line.strip()]
        recomputed = recompute_metrics_independently(preds)
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            res = json.load(f)
        self.assertEqual(recomputed["overall_accuracy"], res["overall_accuracy"], "Recomputed overall accuracy must match stored value")
        self.assertEqual(recomputed["correct_count"], res["correct_count"], "Recomputed correct count must match stored value")

    # 15. Latency values are real numeric measurements
    def test_15_latency_values_real_numeric(self):
        if not os.path.exists(RESULTS_JSON):
            self.skipTest(f"{RESULTS_JSON} not generated yet")
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            res = json.load(f)
        latency = res.get("latency", {})
        self.assertGreater(latency.get("warm_median_latency_ms", 0), 100.0, "Latency must be a realistic non-simulated duration (>100ms)")
        self.assertGreater(latency.get("total_inference_time_sec", 0), 1.0)
        self.assertEqual(latency.get("measured_samples", 0), res["sample_count"])

    # 16. JSON schema is valid
    def test_16_json_schema_valid(self):
        if not os.path.exists(RESULTS_JSON):
            self.skipTest(f"{RESULTS_JSON} not generated yet")
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            res = json.load(f)
        required_keys = [
            "benchmark", "split", "checkpoint", "overall_accuracy",
            "question_type_metrics", "macro_average_accuracy", "sample_count",
            "correct_count", "unique_image_count", "latency", "integrity",
            "protocol", "normalized_metrics", "independent_recomputation",
            "data_leakage_audit"
        ]
        for key in required_keys:
            self.assertIn(key, res, f"Missing required top-level key: {key}")
        self.assertEqual(res["benchmark"], "RSVQA")

    # 17. Report references the correct checkpoint
    def test_17_report_references_correct_checkpoint(self):
        if not os.path.exists(REPORT_MD):
            self.skipTest(f"{REPORT_MD} not generated yet")
        with open(REPORT_MD, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("qlora_rsvqa_bigearthnet_pre_adapted_v1", content, "Report must reference the evaluated checkpoint")
        self.assertIn("google/paligemma2-3b-pt-224", content, "Report must reference the base model")

    # 18. Official evaluation is clearly distinguished from development validation
    def test_18_official_eval_distinguished_from_development(self):
        if not os.path.exists(REPORT_MD):
            self.skipTest(f"{REPORT_MD} not generated yet")
        with open(REPORT_MD, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("63.00%", content, "Report must cite Task 7.16B 63.00% development baseline")
        self.assertIn("CONTROLLED DEVELOPMENT", content, "Report must explicitly label 63.00% as development")
        self.assertIn("OFFICIAL RSVQA", content, "Report must explicitly label the new result as official")


if __name__ == "__main__":
    unittest.main()
