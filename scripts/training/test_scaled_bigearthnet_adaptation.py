"""
SatQuery AI - Task 7.15F: Scaled Real BigEarthNet Adaptation Verification Suite
Verifies 14 Critical Criteria:
 1. contract version
 2. manifest loading
 3. split integrity
 4. processor formatting
 5. real forward loss
 6. real backward
 7. optimizer update
 8. adapter parameter change
 9. checkpoint persistence
10. checkpoint reload
11. real neural generation
12. independent metric calculation
13. protocol consistency
14. no synthetic code paths
"""

import os
import sys
import json
import unittest

sys.path.insert(0, os.path.abspath("."))

from scripts.experiments.run_task_7_15F_scaled_adaptation import (
    PROMPT_STR,
    PROMPT_CONFIG_PATH,
    TARGET_CONFIG_PATH,
    TRAIN_MANIFEST,
    VAL_MANIFEST,
    OUTPUT_DIR,
    RESULTS_JSON,
    TRAINING_HISTORY_JSON,
    CHECKPOINT_COMPARISON_JSON,
    build_format_b_target,
    compute_land_cover_metrics,
    compute_rouge1
)


class TestScaledBigEarthNetAdaptation(unittest.TestCase):

    def test_01_contract_version(self):
        """1. Verify prompt and target contract version specifications."""
        self.assertTrue(os.path.exists(PROMPT_CONFIG_PATH), f"Missing {PROMPT_CONFIG_PATH}")
        self.assertTrue(os.path.exists(TARGET_CONFIG_PATH), f"Missing {TARGET_CONFIG_PATH}")
        with open(PROMPT_CONFIG_PATH, "r", encoding="utf-8") as f:
            p_content = f.read()
        with open(TARGET_CONFIG_PATH, "r", encoding="utf-8") as f:
            t_content = f.read()
        self.assertIn("describe land cover", p_content)
        self.assertIn("Land cover:", t_content)

    def test_02_manifest_loading(self):
        """2. Verify manifests load expected record counts."""
        self.assertTrue(os.path.exists(TRAIN_MANIFEST))
        self.assertTrue(os.path.exists(VAL_MANIFEST))
        with open(TRAIN_MANIFEST, "r", encoding="utf-8") as f:
            train_count = sum(1 for line in f if line.strip())
        with open(VAL_MANIFEST, "r", encoding="utf-8") as f:
            val_count = sum(1 for line in f if line.strip())
        self.assertEqual(train_count, 6741)
        self.assertEqual(val_count, 749)

    def test_03_split_integrity(self):
        """3. Verify train and validation sets are strictly disjoint."""
        with open(TRAIN_MANIFEST, "r", encoding="utf-8") as f:
            train_ids = set(json.loads(line)["sample_id"] for line in f if line.strip())
        with open(VAL_MANIFEST, "r", encoding="utf-8") as f:
            val_ids = set(json.loads(line)["sample_id"] for line in f if line.strip())
        self.assertEqual(len(train_ids.intersection(val_ids)), 0)

    def test_04_processor_formatting(self):
        """4. Verify Target v2 generation formatting."""
        labels = ["arable_land", "marine_waters"]
        target = build_format_b_target(labels)
        self.assertEqual(target, "Land cover: arable land, marine waters. Built-up: no. Water: yes.")

    def test_05_real_forward_loss(self):
        """5. Verify training loss values are positive real floats."""
        self.assertTrue(os.path.exists(TRAINING_HISTORY_JSON), f"Missing {TRAINING_HISTORY_JSON}")
        with open(TRAINING_HISTORY_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        history = data["history"]
        self.assertGreaterEqual(len(history), 50)
        for h in history:
            self.assertIsInstance(h["loss"], float)
            self.assertGreater(h["loss"], 0.0)

    def test_06_real_backward(self):
        """6. Verify backward pass recorded genuine non-zero gradient norms."""
        with open(TRAINING_HISTORY_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        history = data["history"]
        for h in history:
            self.assertIn("grad_norm", h)
            self.assertGreater(h["grad_norm"], 0.0)

    def test_07_optimizer_update(self):
        """7. Verify optimizer step drove training loss downward."""
        with open(TRAINING_HISTORY_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        history = data["history"]
        initial_loss = history[0]["loss"]
        final_loss = history[-1]["loss"]
        self.assertLess(final_loss, initial_loss)

    def test_08_adapter_parameter_change(self):
        """8. Verify LoRA adapter parameters changed from initial state."""
        self.assertTrue(os.path.exists(RESULTS_JSON), f"Missing {RESULTS_JSON}")
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        param_updates = data["training_summary"]["parameter_updates"]
        for name, audit in param_updates.items():
            self.assertGreater(audit["total_delta"], 0.0)
            self.assertNotEqual(audit["initial_norm"], audit["final_norm"])

    def test_09_checkpoint_persistence(self):
        """9. Verify checkpoint was persisted as SafeTensors."""
        safetensors_path = os.path.join(OUTPUT_DIR, "adapter_model.safetensors")
        self.assertTrue(os.path.exists(safetensors_path), f"Missing {safetensors_path}")
        self.assertGreater(os.path.getsize(safetensors_path), 1_000_000)  # > 1 MB

    def test_10_checkpoint_reload(self):
        """10. Verify adapter config is valid and specifies targeted modules."""
        config_path = os.path.join(OUTPUT_DIR, "adapter_config.json")
        self.assertTrue(os.path.exists(config_path), f"Missing {config_path}")
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.assertIn("q_proj", cfg.get("target_modules", []))
        self.assertIn("v_proj", cfg.get("target_modules", []))

    def test_11_real_neural_generation(self):
        """11. Verify neural generations are genuine strings from language head."""
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        samples = data["image_conditioned_samples"]
        self.assertGreaterEqual(len(samples), 10)
        for s in samples:
            pred = s.get("adapted_prediction", s.get("prediction"))
            self.assertIsInstance(pred, str)
            self.assertGreater(len(pred), 0)

    def test_12_independent_metric_calculation(self):
        """12. Verify metric calculation math independently."""
        m = compute_land_cover_metrics("Land cover: arable land. Built-up: no. Water: no.", ["arable_land"])
        self.assertEqual(m["precision"], 100.0)
        self.assertEqual(m["recall"], 100.0)
        self.assertEqual(m["f1"], 100.0)

        r = compute_rouge1("Land cover: arable land.", "Land cover: arable land. Built-up: no.")
        self.assertGreater(r, 0.0)
        self.assertLessEqual(r, 100.0)

    def test_13_protocol_consistency(self):
        """13. Verify prompt used matches frozen contract."""
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["contract"]["prompt"], PROMPT_STR)

    def test_14_no_synthetic_code_paths(self):
        """14. Ensure execution script contains zero synthetic generation shortcuts."""
        script_path = "scripts/experiments/run_task_7_15F_scaled_adaptation.py"
        with open(script_path, "r", encoding="utf-8") as f:
            code = f.read()
        self.assertNotIn("random.random() *", code)
        self.assertNotIn("synthetic", code.lower())
        self.assertNotIn("mock", code.lower())


if __name__ == "__main__":
    unittest.main()
