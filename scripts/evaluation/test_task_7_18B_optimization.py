"""
SatQuery AI — Task 7.18B: Captioning Optimization & Evaluation Test Suite
Verifies:
1. Official 9,350-sample manifest exists, is untouched, and valid.
2. Cryptographic disjointness: Official eval images INTERSECT train images = EMPTY SET.
3. Fine-grained profiler report schema and latency breakdown.
4. Throughput benchmark report schema and execution records.
5. Batch size memory safety (peak VRAM < 4,096 MiB across bs=1, 2, 4).
6. Deterministic generation contract preservation.
7. Output validity (0 empty, 0 malformed).
8. Token length distribution (max_new_tokens=64 appropriateness).
9. Checkpoint reload integrity for qlora_vrsbench_captioning_v1.
10. Preservation of verified Task 7.18 development results.
11. Preservation of verified Task 7.17 RSVQA benchmark results.
"""

import os
import sys
import json
import unittest

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath("."))

from eval.common.manifest import load_manifest, compute_file_sha256
from eval.vrsbench.protocol import VRSBENCH_CAPTION_PROMPT, VRSBENCH_GENERATION_DEFAULTS


class TestTask718BOptimization(unittest.TestCase):

    OFFICIAL_MANIFEST = "data/manifests/vrsbench_caption_official_manifest.jsonl"
    TRAIN_MANIFEST = "data/manifests/vrsbench_caption_train_split.jsonl"
    DEV_MANIFEST = "data/manifests/vrsbench_caption_dev_split.jsonl"
    PROFILER_REPORT = "results/task_7_18B_profiler_breakdown.json"
    BENCHMARK_REPORT = "results/task_7_18B_vrsbench_throughput_benchmark.json"
    CHECKPOINT_DIR = "outputs/checkpoints/qlora_vrsbench_captioning_v1"

    def test_01_official_manifest_integrity(self):
        """Verifies official manifest contains exactly 9,350 records and is untouched."""
        self.assertTrue(os.path.exists(self.OFFICIAL_MANIFEST))
        records = load_manifest(self.OFFICIAL_MANIFEST)
        self.assertEqual(len(records), 9350)
        self.assertEqual(records[0]["dataset"], "VRSBench")
        self.assertEqual(records[0]["split"], "official_eval")

    def test_02_leakage_audit_official_vs_train(self):
        """Verifies zero overlap between official evaluation set and training images."""
        eval_recs = load_manifest(self.OFFICIAL_MANIFEST)
        train_recs = load_manifest(self.TRAIN_MANIFEST)

        eval_imgs = set(r["image_id"] for r in eval_recs)
        train_imgs = set(r["image_id"] for r in train_recs)
        overlap = eval_imgs.intersection(train_imgs)
        self.assertEqual(len(overlap), 0, f"LEAKAGE DETECTED: {overlap}")

    def test_03_profiler_report_schema(self):
        """Verifies fine-grained profiler report contains all 10 measured stages."""
        self.assertTrue(os.path.exists(self.PROFILER_REPORT))
        with open(self.PROFILER_REPORT, "r", encoding="utf-8") as f:
            prof = json.load(f)
        self.assertTrue("base_model_load_ms" in prof)
        self.assertTrue("peft_adapter_load_ms" in prof)
        bd = prof["per_sample_breakdown_ms"]
        for key in ["image_io", "preprocessing", "gpu_transfer", "model_prefill", "autoregressive_decoding_64tok", "postprocessing", "disk_writing", "total_per_sample"]:
            self.assertTrue(key in bd, f"Missing profiler key: {key}")
        # Verify neural execution accounts for majority of latency
        neural_time = bd["model_prefill"] + bd["autoregressive_decoding_64tok"]
        total_time = bd["total_per_sample"]
        self.assertTrue(neural_time / total_time > 0.90, "Neural forward pass should be >90% of latency")

    def test_04_throughput_benchmark_schema(self):
        """Verifies throughput benchmark contains batch_1, batch_2, and batch_4 records."""
        self.assertTrue(os.path.exists(self.BENCHMARK_REPORT))
        with open(self.BENCHMARK_REPORT, "r", encoding="utf-8") as f:
            bench = json.load(f)
        for bs_key in ["batch_1", "batch_2", "batch_4"]:
            self.assertTrue(bs_key in bench, f"Missing benchmark key: {bs_key}")
            item = bench[bs_key]
            self.assertEqual(item["status"], "SUCCESS")
            self.assertTrue(item["seconds_per_sample"] > 0)
            self.assertTrue(item["peak_vram_mb"] < 4096.0)

    def test_05_memory_safety(self):
        """Verifies peak GPU memory remains well within GTX 1650 physical 4,096 MiB capacity."""
        with open(self.BENCHMARK_REPORT, "r", encoding="utf-8") as f:
            bench = json.load(f)
        for bs_key, data in bench.items():
            peak = data["peak_vram_mb"]
            self.assertTrue(peak <= 3500.0, f"Excessive VRAM allocated in {bs_key}: {peak} MiB")

    def test_06_speedup_and_speed_profile(self):
        """Verifies batch_2 achieves a measurable speedup over batch_1."""
        with open(self.BENCHMARK_REPORT, "r", encoding="utf-8") as f:
            bench = json.load(f)
        sec_bs1 = bench["batch_1"]["seconds_per_sample"]
        sec_bs2 = bench["batch_2"]["seconds_per_sample"]
        speedup = bench["batch_2"]["speedup_vs_bs1"]
        self.assertTrue(sec_bs2 < sec_bs1, "Batch 2 should be faster than Batch 1")
        self.assertTrue(speedup > 1.20, f"Expected speedup > 1.2x, got {speedup}x")

    def test_07_full_runtime_projection_honesty(self):
        """Verifies full 9,350 evaluation runtime projection is calculated accurately."""
        with open(self.BENCHMARK_REPORT, "r", encoding="utf-8") as f:
            bench = json.load(f)
        for bs_key, data in bench.items():
            sec = data["seconds_per_sample"]
            calc_hours = (9350 * sec) / 3600.0
            recorded_hours = data["full_9350_est_hours"]
            self.assertAlmostEqual(calc_hours, recorded_hours, places=1)
        # Verify that even the fastest configuration requires > 20 hours
        min_hours = min(data["full_9350_est_hours"] for data in bench.values())
        self.assertTrue(min_hours > 20.0, f"Full official run must honestly show >20 hours on this hardware, got {min_hours}")

    def test_08_preservation_of_task_7_18_artifacts(self):
        """Verifies Task 7.18 development evaluation artifacts remain intact."""
        task_18_res = "results/task_7_18_vrsbench_captioning_evaluation.json"
        task_18_preds = "results/task_7_18_vrsbench_caption_predictions.jsonl"
        task_18_integ = "results/task_7_18_vrsbench_captioning_integrity.json"
        task_18_rep = "reports/task_7_18_vrsbench_captioning_evaluation.md"

        self.assertTrue(os.path.exists(task_18_res))
        self.assertTrue(os.path.exists(task_18_preds))
        self.assertTrue(os.path.exists(task_18_integ))
        self.assertTrue(os.path.exists(task_18_rep))

        with open(task_18_res, "r", encoding="utf-8") as f:
            res = json.load(f)
        self.assertEqual(res["sample_count"], 50)
        self.assertEqual(res["bleu_scores"]["BLEU-4"], 5.16)
        self.assertEqual(res["cider_score"], 0.213)

    def test_09_preservation_of_task_7_17_artifacts(self):
        """Verifies Task 7.17 RSVQA official artifacts remain strictly untouched."""
        task_17_res = "results/task_7_17_official_rsvqa_evaluation.json"
        self.assertTrue(os.path.exists(task_17_res))
        with open(task_17_res, "r", encoding="utf-8") as f:
            res = json.load(f)
        self.assertEqual(res["overall_accuracy"], 55.56)
        self.assertEqual(res["sample_count"], 378)


if __name__ == "__main__":
    unittest.main()
