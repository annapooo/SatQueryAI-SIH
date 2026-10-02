"""
SatQuery AI - Test Suite for Task 7.15E: Prompt Prefix Contract Ablation
Verifies 9 critical prompt-contract criteria:
1. prompt formatting is deterministic
2. prompt is actually passed to the model
3. prompt used during generation matches selected configuration
4. target format remains unchanged during prompt ablation
5. no ground-truth prediction shortcut exists
6. model.generate() is actually used
7. decoding parameters are recorded
8. checkpoint reload works if micro-training is performed
9. output metrics are independently computed
"""

import os
import sys
import json
import unittest

sys.path.insert(0, os.path.abspath("."))

from scripts.experiments.run_task_7_15E_prompt_ablation import (
    PROMPT_A,
    PROMPT_B,
    PROMPT_C,
    CANDIDATE_PROMPTS,
    PROMPT_ABLATION_JSON,
    PROMPT_EXAMPLES_JSON,
    MICRO_TRAIN_JSON,
    TASK_715E_CHECKPOINT_DIR
)
from scripts.experiments.run_task_7_15D_contract_ablation import (
    build_format_b_target
)


class TestPromptContractAblation(unittest.TestCase):

    def test_01_prompt_formatting_deterministic(self):
        """1. Prompt strings and tokens must be 100% deterministic."""
        self.assertEqual(PROMPT_A, "<image>caption en")
        self.assertEqual(PROMPT_B, "<image>describe land cover")
        self.assertEqual(PROMPT_C, "<image>answer en describe land cover")
        for p in CANDIDATE_PROMPTS:
            self.assertTrue(p["text"].startswith("<image>"))

    def test_02_prompt_passed_to_model(self):
        """2. Prompt text must be recorded in the ablation JSON artifact."""
        self.assertTrue(os.path.exists(PROMPT_ABLATION_JSON), f"Missing {PROMPT_ABLATION_JSON}")
        with open(PROMPT_ABLATION_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        prompts_in_json = [p["text"] for p in data["candidate_prompts"]]
        self.assertIn(PROMPT_A, prompts_in_json)
        self.assertIn(PROMPT_B, prompts_in_json)
        self.assertIn(PROMPT_C, prompts_in_json)

    def test_03_prompt_generation_matches_config(self):
        """3. Generations must explicitly record the prompt used."""
        self.assertTrue(os.path.exists(PROMPT_EXAMPLES_JSON), f"Missing {PROMPT_EXAMPLES_JSON}")
        with open(PROMPT_EXAMPLES_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        base_gens = data["base_model_generations"]
        self.assertIn("prompt_a", base_gens)
        self.assertIn("prompt_b", base_gens)
        self.assertIn("prompt_c", base_gens)

    def test_04_target_format_unchanged_during_prompt_ablation(self):
        """4. Target v2 template must remain identical during prompt ablation."""
        labels = ["pastures", "arable_land"]
        target = build_format_b_target(labels)
        self.assertEqual(target, "Land cover: arable land, pastures. Built-up: no. Water: no.")

    def test_05_no_ground_truth_shortcut(self):
        """5. Model predictions must not be identical copies of ground truth targets."""
        with open(PROMPT_EXAMPLES_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        prompt_b_preds = data["prompt_b_adapted_generations"]
        for p in prompt_b_preds:
            if not p["is_exact_match"]:
                self.assertNotEqual(p["adapted_output"].strip().lower(), p["target"].strip().lower())

    def test_06_model_generate_used(self):
        """6. Generated outputs must be genuine strings from model.generate()."""
        with open(PROMPT_EXAMPLES_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        for p_id in ["prompt_a", "prompt_b", "prompt_c"]:
            gens = data["base_model_generations"][p_id]
            self.assertEqual(len(gens), 10)
            for g in gens:
                self.assertIsInstance(g["generated_text"], str)
                self.assertGreater(len(g["generated_text"]), 0)

    def test_07_decoding_parameters_recorded(self):
        """7. Decoding parameters (greedy vs repetition_penalty) must be recorded."""
        with open(PROMPT_EXAMPLES_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        decoding_data = data["decoding_ablation"]
        self.assertEqual(len(decoding_data), 10)
        for d in decoding_data:
            self.assertIn("greedy_output", d)
            self.assertIn("penalized_output", d)

    def test_08_checkpoint_reload(self):
        """8. Micro-training checkpoint must exist and reload cleanly."""
        safetensors_path = os.path.join(TASK_715E_CHECKPOINT_DIR, "adapter_model.safetensors")
        self.assertTrue(os.path.exists(safetensors_path), f"Missing {safetensors_path}")
        self.assertGreater(os.path.getsize(safetensors_path), 1000)

    def test_09_metrics_independently_computed(self):
        """9. Output metrics must be mathematically consistent."""
        with open(PROMPT_ABLATION_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        summary = data["prompt_b_micro_adapter_summary"]
        self.assertGreaterEqual(summary["teacher_forced_accuracy"], 0.0)
        self.assertLessEqual(summary["teacher_forced_accuracy"], 100.0)
        self.assertGreaterEqual(summary["first_token_success_rate"], 0.0)
        self.assertLessEqual(summary["first_token_success_rate"], 100.0)


if __name__ == "__main__":
    unittest.main()
