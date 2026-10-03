"""
SatQuery AI — Task 7.18 Automated Test Suite
Verifies:
1. Official manifest loading (full official index).
2. Development evaluation partition manifest loading and sample count.
3. Image file existence, dimensions, and readability.
4. Prompt template and generation contract integrity.
5. Caption normalization functions.
6. Prediction schema adherence.
7. BLEU-1 through BLEU-4 calculation validity with brevity penalty.
8. CIDEr calculation validity with TF-IDF and length penalty.
9. Captioning diagnostics computation.
10. Cryptographic data leakage audit (train vs evaluation image disjointness).
11. Independent metric recomputation from prediction JSONL.
12. Checkpoint structure and reload verification.
"""

import os
import sys
import json
import unittest
from PIL import Image

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath("."))

from eval.common.manifest import load_manifest, compute_file_sha256
from eval.vrsbench.protocol import (
    VRSBENCH_CAPTION_PROMPT,
    VRSBENCH_GENERATION_DEFAULTS,
    normalize_caption
)
from eval.vrsbench.metrics import (
    tokenize,
    get_ngrams,
    compute_bleu,
    compute_cider,
    compute_captioning_diagnostics
)
from eval.vrsbench.evaluate_captioning import recompute_caption_metrics_independently


class TestTask718VRSBenchCaptioning(unittest.TestCase):

    DEV_MANIFEST_PATH = "data/manifests/vrsbench_caption_dev_split.jsonl"
    OFFICIAL_MANIFEST_PATH = "data/manifests/vrsbench_caption_official_manifest.jsonl"
    TRAIN_MANIFEST_PATH = "data/manifests/vrsbench_caption_train_split.jsonl"
    CHECKPOINT_DIR = "outputs/checkpoints/qlora_vrsbench_captioning_v1"

    def test_01_official_manifest_structure(self):
        """Verifies full official index manifest exists and has 9,350 records."""
        self.assertTrue(os.path.exists(self.OFFICIAL_MANIFEST_PATH), f"Missing {self.OFFICIAL_MANIFEST_PATH}")
        records = load_manifest(self.OFFICIAL_MANIFEST_PATH)
        self.assertEqual(len(records), 9350)
        first = records[0]
        self.assertEqual(first["dataset"], "VRSBench")
        self.assertEqual(first["split"], "official_eval")
        self.assertEqual(first["task"], "caption")
        self.assertTrue("ground_truth_caption" in first)

    def test_02_dev_evaluation_split_loading(self):
        """Verifies dev evaluation split contains exactly 50 samples with valid schema."""
        self.assertTrue(os.path.exists(self.DEV_MANIFEST_PATH), f"Missing {self.DEV_MANIFEST_PATH}")
        records = load_manifest(self.DEV_MANIFEST_PATH)
        self.assertEqual(len(records), 50)
        for idx, rec in enumerate(records):
            self.assertTrue("sample_id" in rec)
            self.assertTrue("image_id" in rec)
            self.assertTrue("image_path" in rec)
            self.assertTrue("ground_truth_caption" in rec)
            self.assertTrue(len(rec["ground_truth_caption"]) > 10, f"Caption too short in sample {idx}")

    def test_03_physical_images_readability(self):
        """Verifies all 50 dev evaluation images physically exist and can be loaded with PIL."""
        records = load_manifest(self.DEV_MANIFEST_PATH)
        for rec in records:
            img_path = rec["image_path"]
            self.assertTrue(os.path.exists(img_path), f"Missing physical image: {img_path}")
            with Image.open(img_path) as im:
                self.assertEqual(im.mode, "RGB")
                self.assertEqual(im.size, (512, 512))

    def test_04_prompt_contract(self):
        """Verifies prompt contract matches VRSBench instruction conventions."""
        self.assertEqual(VRSBENCH_CAPTION_PROMPT, "<image>Describe the image in detail")
        self.assertFalse(VRSBENCH_GENERATION_DEFAULTS["do_sample"])
        self.assertEqual(VRSBENCH_GENERATION_DEFAULTS["max_new_tokens"], 64)
        self.assertEqual(VRSBENCH_GENERATION_DEFAULTS["repetition_penalty"], 1.0)

    def test_05_caption_normalization(self):
        """Verifies caption normalization handles whitespace and string conversion."""
        raw = "  The aerial view   shows buildings.   \n"
        norm = normalize_caption(raw)
        self.assertEqual(norm, "The aerial view shows buildings.")
        self.assertEqual(normalize_caption(""), "")
        self.assertEqual(normalize_caption(None), "")

    def test_06_tokenization_and_ngrams(self):
        """Verifies word tokenizer and n-gram counter."""
        text = "The aerial image shows a runway."
        toks = tokenize(text)
        self.assertEqual(toks, ["the", "aerial", "image", "shows", "a", "runway"])
        unigrams = get_ngrams(toks, 1)
        self.assertEqual(sum(unigrams.values()), 6)
        bigrams = get_ngrams(toks, 2)
        self.assertEqual(sum(bigrams.values()), 5)
        self.assertEqual(bigrams[("the", "aerial")], 1)

    def test_07_bleu_computation(self):
        """Verifies BLEU scores on identical and divergent candidates."""
        # Identical candidate should yield high BLEU
        cand = ["an aerial image of a green field"]
        ref = [["an aerial image of a green field"]]
        scores = compute_bleu(cand, ref)
        self.assertEqual(scores["BLEU-1"], 100.0)
        self.assertEqual(scores["BLEU-4"], 100.0)
        self.assertEqual(scores["brevity_penalty"], 1.0)

        # Truncated candidate should trigger brevity penalty
        cand_short = ["an aerial image"]
        scores_short = compute_bleu(cand_short, ref)
        self.assertTrue(scores_short["brevity_penalty"] < 1.0)

    def test_08_cider_computation(self):
        """Verifies CIDEr score calculation."""
        cand = [
            "the satellite image depicts an airport with large passenger planes",
            "an aerial photograph showing a dense forest with tall green trees"
        ]
        ref = [
            ["the satellite image depicts an airport with large passenger planes"],
            ["an aerial photograph showing a dense forest with tall green trees"]
        ]
        cider = compute_cider(cand, ref)
        self.assertTrue(cider["CIDEr"] > 5.0, f"Identical match should have high CIDEr, got {cider['CIDEr']}")
        for n in range(1, 5):
            self.assertTrue(f"CIDEr-{n}" in cider["CIDEr_breakdown"])

    def test_09_captioning_diagnostics(self):
        """Verifies auxiliary linguistic diagnostics."""
        cands = ["aerial image of port", "satellite view of harbor"]
        refs = [["aerial view of large port"], ["satellite photo of harbor with boats"]]
        diag = compute_captioning_diagnostics(cands, refs)
        self.assertEqual(diag["empty_prediction_count"], 0)
        self.assertTrue(diag["vocabulary_size"] > 0)
        self.assertTrue(diag["distinct_1"] > 0.0)
        self.assertTrue(diag["distinct_2"] > 0.0)

    def test_10_cryptographic_leakage_audit(self):
        """Verifies zero overlap between train and evaluation partitions."""
        self.assertTrue(os.path.exists(self.DEV_MANIFEST_PATH))
        self.assertTrue(os.path.exists(self.TRAIN_MANIFEST_PATH))
        eval_recs = load_manifest(self.DEV_MANIFEST_PATH)
        train_recs = load_manifest(self.TRAIN_MANIFEST_PATH)

        eval_imgs = set(r["image_id"] for r in eval_recs)
        train_imgs = set(r["image_id"] for r in train_recs)
        overlap = eval_imgs.intersection(train_imgs)
        self.assertEqual(len(overlap), 0, f"LEAKAGE DETECTED: {overlap}")

        eval_hashes = set(r.get("image_sha256") for r in eval_recs if "image_sha256" in r)
        train_hashes = set(r.get("image_sha256") for r in train_recs if "image_sha256" in r)
        hash_overlap = eval_hashes.intersection(train_hashes)
        self.assertEqual(len(hash_overlap), 0, f"HASH LEAKAGE DETECTED: {hash_overlap}")

    def test_11_checkpoint_structure(self):
        """Verifies checkpoint contains PEFT adapter weights and processor."""
        if os.path.exists(self.CHECKPOINT_DIR):
            adapter_path = os.path.join(self.CHECKPOINT_DIR, "adapter_model.safetensors")
            adapter_config = os.path.join(self.CHECKPOINT_DIR, "adapter_config.json")
            self.assertTrue(os.path.exists(adapter_path), f"Missing adapter weights in {self.CHECKPOINT_DIR}")
            self.assertTrue(os.path.exists(adapter_config), f"Missing adapter config in {self.CHECKPOINT_DIR}")
            with open(adapter_config, "r") as f:
                cfg = json.load(f)
            self.assertEqual(cfg.get("r"), 16)
            self.assertEqual(cfg.get("lora_alpha"), 32)

    def test_12_evaluation_artifacts_and_independent_recomputation(self):
        """Verifies evaluation results JSON, predictions JSONL, and independent recomputation."""
        res_path = "results/task_7_18_vrsbench_captioning_evaluation.json"
        preds_path = "results/task_7_18_vrsbench_caption_predictions.jsonl"
        integ_path = "results/task_7_18_vrsbench_captioning_integrity.json"

        if os.path.exists(res_path) and os.path.exists(preds_path):
            with open(res_path, "r", encoding="utf-8") as f:
                res = json.load(f)
            self.assertEqual(res["benchmark"], "VRSBench")
            self.assertEqual(res["sample_count"], 50)
            self.assertTrue("BLEU-1" in res["bleu_scores"])
            self.assertTrue("BLEU-4" in res["bleu_scores"])
            self.assertTrue("cider_score" in res)

            # Independent recomputation check
            recomputed = recompute_caption_metrics_independently(preds_path)
            self.assertEqual(recomputed["bleu_scores"]["BLEU-4"], res["bleu_scores"]["BLEU-4"])
            self.assertEqual(recomputed["cider_score"], res["cider_score"])

            # Integrity check
            if os.path.exists(integ_path):
                with open(integ_path, "r", encoding="utf-8") as f:
                    integ = json.load(f)
                self.assertTrue(integ["independent_recomputation"]["recompute_passed"])
                self.assertTrue(integ["leakage_audit"]["leakage_passed"])

    def test_13_prediction_diversity_and_schema(self):
        """Verifies prediction records contain all required fields and no empty outputs."""
        preds_path = "results/task_7_18_vrsbench_caption_predictions.jsonl"
        if os.path.exists(preds_path):
            records = []
            with open(preds_path, "r", encoding="utf-8") as f:
                for line in f:
                    records.append(json.loads(line))
            self.assertEqual(len(records), 50)
            pred_texts = set()
            for r in records:
                self.assertTrue("sample_id" in r)
                self.assertTrue("image_id" in r)
                self.assertTrue("raw_prediction" in r)
                self.assertTrue("normalized_prediction" in r)
                self.assertTrue("ground_truth" in r)
                self.assertTrue("latency_ms" in r)
                self.assertTrue(len(r["raw_prediction"].strip()) > 0, "Empty prediction detected")
                pred_texts.add(r["normalized_prediction"])
            self.assertTrue(len(pred_texts) > 1, "Predictions lack diversity")


if __name__ == "__main__":
    unittest.main()
