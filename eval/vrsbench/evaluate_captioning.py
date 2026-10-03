"""
SatQuery AI — VRSBench Captioning Evaluation CLI
Entrypoint for evaluating single-image captioning capability:
python -m eval.vrsbench.evaluate_captioning --checkpoint outputs/checkpoints/qlora_vrsbench_captioning_v1 --split data/manifests/vrsbench_caption_dev_split.jsonl
"""

import os
import sys
import json
import argparse
from typing import Optional, Dict, Any

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath("."))

from eval.vrsbench.captioning_evaluator import VRSBenchCaptionEvaluator, DEFAULT_BASE_MODEL_ID
from eval.vrsbench.metrics import compute_bleu, compute_cider, compute_captioning_diagnostics
from eval.common.manifest import compute_file_sha256


def recompute_caption_metrics_independently(predictions_path: str) -> Dict[str, Any]:
    """
    Independently reads the saved prediction JSONL file from disk
    and recomputes BLEU-1..4 and CIDEr from scratch.
    """
    if not os.path.exists(predictions_path):
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

    hypotheses = []
    references = []
    with open(predictions_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            hypotheses.append(item.get("normalized_prediction", ""))
            references.append([item.get("ground_truth", "")])

    bleu = compute_bleu(hypotheses, references)
    cider = compute_cider(hypotheses, references)
    diag = compute_captioning_diagnostics(hypotheses, references)

    return {
        "sample_count": len(hypotheses),
        "bleu_scores": bleu,
        "cider_score": cider["CIDEr"],
        "cider_breakdown": cider["CIDEr_breakdown"],
        "diagnostics": diag
    }


def main():
    parser = argparse.ArgumentParser(description="Official VRSBench Captioning Evaluator")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to LoRA checkpoint directory (or None for zero-shot base model)."
    )
    parser.add_argument(
        "--split",
        type=str,
        default="data/manifests/vrsbench_caption_dev_split.jsonl",
        help="Path to evaluation manifest (JSONL)."
    )
    parser.add_argument(
        "--train-manifest",
        type=str,
        default=None,
        help="Optional path to training manifest for leakage auditing."
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=DEFAULT_BASE_MODEL_ID,
        help="Path or HuggingFace ID of base PaliGemma 2 model."
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional max sample cap (for quick validation or smoke tests)."
    )
    parser.add_argument(
        "--output-results",
        type=str,
        default="results/task_7_18_vrsbench_captioning_evaluation.json",
        help="Path for machine-readable JSON evaluation summary."
    )
    parser.add_argument(
        "--output-predictions",
        type=str,
        default="results/task_7_18_vrsbench_caption_predictions.jsonl",
        help="Path for per-sample predictions JSONL."
    )
    parser.add_argument(
        "--output-integrity",
        type=str,
        default="results/task_7_18_vrsbench_captioning_integrity.json",
        help="Path for integrity verification JSON."
    )

    args = parser.parse_args()

    print("==================================================================")
    print(" SATQUERY AI — VRSBench CAPTIONING EVALUATION HARNESS ")
    print("==================================================================")
    print(f"Checkpoint:       {args.checkpoint if args.checkpoint else '[BASE MODEL ZERO-SHOT]'}")
    print(f"Evaluation Split: {args.split}")
    print(f"Base Model:       {args.base_model}")
    print(f"Max Samples:      {args.max_samples if args.max_samples else 'ALL'}")
    print("------------------------------------------------------------------")

    evaluator = VRSBenchCaptionEvaluator(
        checkpoint_dir=args.checkpoint,
        base_model_id=args.base_model,
    )

    result, predictions, leakage_audit = evaluator.evaluate_manifest(
        manifest_path=args.split,
        max_samples=args.max_samples,
        train_manifest_path=args.train_manifest
    )

    # 1. Save predictions JSONL
    os.makedirs(os.path.dirname(args.output_predictions), exist_ok=True)
    with open(args.output_predictions, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[Results] Saved {len(predictions)} prediction records to: {args.output_predictions}")

    # 2. Independent Metric Recomputation from saved file
    recomputed = recompute_caption_metrics_independently(args.output_predictions)
    recompute_match_bleu = (recomputed["bleu_scores"]["BLEU-4"] == result.bleu_scores["BLEU-4"])
    recompute_match_cider = (recomputed["cider_score"] == result.cider_score)
    metric_recompute_passed = recompute_match_bleu and recompute_match_cider

    # 3. Save Integrity Record
    integrity_record = {
        "benchmark": "VRSBench",
        "split": result.split,
        "checkpoint": result.checkpoint,
        "sample_count": result.sample_count,
        "predictions_file": args.output_predictions,
        "predictions_sha256": compute_file_sha256(args.output_predictions),
        "leakage_audit": leakage_audit,
        "generation_integrity": result.integrity,
        "independent_recomputation": {
            "recomputed_bleu": recomputed["bleu_scores"],
            "recomputed_cider": recomputed["cider_score"],
            "evaluator_bleu": result.bleu_scores,
            "evaluator_cider": result.cider_score,
            "bleu_match": recompute_match_bleu,
            "cider_match": recompute_match_cider,
            "recompute_passed": metric_recompute_passed
        }
    }
    os.makedirs(os.path.dirname(args.output_integrity), exist_ok=True)
    with open(args.output_integrity, "w", encoding="utf-8") as f:
        json.dump(integrity_record, f, indent=2, ensure_ascii=False)
    print(f"[Results] Saved integrity verification to: {args.output_integrity}")

    # 4. Save Main Evaluation JSON
    result_dict = result.to_dict()
    result_dict["independent_recomputation"] = integrity_record["independent_recomputation"]
    result_dict["leakage_audit"] = leakage_audit
    os.makedirs(os.path.dirname(args.output_results), exist_ok=True)
    with open(args.output_results, "w", encoding="utf-8") as f:
        json.dump(result_dict, f, indent=2, ensure_ascii=False)
    print(f"[Results] Saved evaluation summary to: {args.output_results}")

    # Print Summary Table
    print("\n------------------------------------------------------------------")
    print(f" EVALUATION SUMMARY: {result.benchmark} ({result.split})")
    print("------------------------------------------------------------------")
    print(f"Checkpoint:             {result.checkpoint}")
    print(f"Sample Count:           {result.sample_count}")
    print(f"Unique Images:          {result.unique_image_count}")
    print(f"BLEU-1:                 {result.bleu_scores.get('BLEU-1', 0.0):.2f}%")
    print(f"BLEU-2:                 {result.bleu_scores.get('BLEU-2', 0.0):.2f}%")
    print(f"BLEU-3:                 {result.bleu_scores.get('BLEU-3', 0.0):.2f}%")
    print(f"BLEU-4:                 {result.bleu_scores.get('BLEU-4', 0.0):.2f}%")
    print(f"CIDEr:                  {result.cider_score:.3f}")
    print(f"Brevity Penalty:        {result.bleu_scores.get('brevity_penalty', 0.0):.4f}")
    print(f"Mean Hyp Tokens:        {result.diagnostics.get('mean_hypothesis_tokens', 0.0)}")
    print(f"Mean Ref Tokens:        {result.diagnostics.get('mean_reference_tokens', 0.0)}")
    print(f"Warm Median Latency:    {result.latency.get('warm_median_latency_ms', 0):.1f} ms")
    print(f"Independent Recompute:  {'PASS' if metric_recompute_passed else 'FAIL'}")
    print(f"Leakage Audit Verdict:  {leakage_audit['verdict']}")
    print("------------------------------------------------------------------")

    evaluator.unload_model()
    return result_dict


if __name__ == "__main__":
    main()
