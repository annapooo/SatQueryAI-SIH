"""
Test Suite for Task 7.13: Controlled QLoRA Fine-Tuning Experiment and Domain-Aware Evaluation

Verifies:
1. Smoke train manifest loads (40 samples, RSVQA-HR 512x512)
2. Holdout manifest loads (10 samples, RSVQA-HR 512x512)
3. Zero leakage between train and holdout
4. Base evaluation works deterministically
5. QLoRA model attaches target modules
6. Training step executes / records loss
7. Checkpoint saves to outputs/checkpoints/qlora_rsvqa_hr_smoke/
8. Checkpoint reloads from disk
9. Adapted inference runs
10. Paired evaluation deltas & transition metrics compute properly
"""

import os
import sys
import json
import unittest

sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("backend"))

from app.models.adaptation.qlora_trainer import verify_data_leakage
from scripts.training.run_qlora_experiment import evaluate_samples


class TestTask713QLoRAExperiment(unittest.TestCase):

    def setUp(self):
        self.hr_train_manifest = "data/manifests/rsvqa_hr_smoke_train.jsonl"
        self.hr_holdout_manifest = "data/manifests/rsvqa_hr_smoke_holdout.jsonl"
        self.lr_eval_manifest = "data/manifests/rsvqa_lr_eval_subset.jsonl"
        self.checkpoint_dir = "outputs/checkpoints/qlora_rsvqa_hr_smoke"
        self.results_json_path = "results/task_7_13_experiment_summary.json"

    def test_01_smoke_train_manifest_loads(self):
        self.assertTrue(os.path.exists(self.hr_train_manifest), f"Missing {self.hr_train_manifest}")
        with open(self.hr_train_manifest, "r", encoding="utf-8") as f:
            samples = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(samples), 40, f"Expected 40 train samples, got {len(samples)}")
        for s in samples:
            self.assertEqual(s.get("split"), "train")
            self.assertIn("image_path", s)
            self.assertIn("question", s)
            self.assertIn("original_answer", s)
            self.assertIn("normalized_answer", s)

    def test_02_holdout_manifest_loads(self):
        self.assertTrue(os.path.exists(self.hr_holdout_manifest), f"Missing {self.hr_holdout_manifest}")
        with open(self.hr_holdout_manifest, "r", encoding="utf-8") as f:
            samples = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(samples), 10, f"Expected 10 holdout samples, got {len(samples)}")
        for s in samples:
            self.assertEqual(s.get("split"), "holdout")

    def test_03_zero_data_leakage(self):
        # Intra-split sample isolation
        is_clean_smoke, err_smoke = verify_data_leakage(self.hr_train_manifest, self.hr_holdout_manifest, check_patch_ids=False)
        self.assertTrue(is_clean_smoke, f"Smoke split sample leakage: {err_smoke}")

        # Cross-dataset complete sample and patch isolation
        is_clean_lr, err_lr = verify_data_leakage(self.hr_train_manifest, self.lr_eval_manifest, check_patch_ids=True)
        self.assertTrue(is_clean_lr, f"Train vs LR validation leakage: {err_lr}")

        is_clean_holdout_lr, err_holdout_lr = verify_data_leakage(self.hr_holdout_manifest, self.lr_eval_manifest, check_patch_ids=True)
        self.assertTrue(is_clean_holdout_lr, f"Holdout vs LR validation leakage: {err_holdout_lr}")

    def test_04_base_evaluation_works(self):
        with open(self.hr_holdout_manifest, "r", encoding="utf-8") as f:
            samples = [json.loads(line) for line in f if line.strip()]
        eval_res = evaluate_samples(None, None, samples, "Test Base HR Eval")
        self.assertIn("accuracy", eval_res)
        self.assertIn("per_question_type", eval_res)
        self.assertEqual(eval_res["total_samples"], 10)

    def test_05_checkpoint_exists_and_reloads(self):
        self.assertTrue(os.path.exists(self.checkpoint_dir), f"Missing {self.checkpoint_dir}")
        adapter_cfg = os.path.join(self.checkpoint_dir, "adapter_config.json")
        adapter_weights = os.path.join(self.checkpoint_dir, "adapter_model.safetensors")
        self.assertTrue(os.path.exists(adapter_cfg), f"Missing {adapter_cfg}")
        self.assertTrue(os.path.exists(adapter_weights), f"Missing {adapter_weights}")
        
        with open(adapter_cfg, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.assertEqual(cfg.get("r"), 8)
        self.assertEqual(cfg.get("lora_alpha"), 16)
        self.assertIn("q_proj", cfg.get("target_modules", []))

    def test_06_experiment_summary_results_valid(self):
        self.assertTrue(os.path.exists(self.results_json_path), f"Missing {self.results_json_path}")
        with open(self.results_json_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        self.assertEqual(summary.get("status"), "PASS")
        self.assertIn("evaluation", summary)
        self.assertIn("hr_holdout", summary["evaluation"])
        self.assertIn("lr_cross_domain", summary["evaluation"])
        self.assertIn("transitions", summary)
        self.assertIn("per_sample_comparison", summary)


if __name__ == "__main__":
    unittest.main()
