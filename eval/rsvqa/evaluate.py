"""
SatQuery AI — RSVQA Official Evaluation CLI
Command-line entrypoint for reproducing official RSVQA evaluation:
python -m eval.rsvqa.evaluate --checkpoint outputs/checkpoints/qlora_rsvqa_bigearthnet_pre_adapted_v1 --split data/manifests/rsvqa_lr_val_split.jsonl
"""

import os
import sys
import json
import argparse
from typing import Optional

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath("."))

from eval.rsvqa.evaluator import RSVQAOfficialEvaluator, DEFAULT_BASE_MODEL_ID
from eval.common.integrity import recompute_metrics_independently


def main():
    parser = argparse.ArgumentParser(description="Official RSVQA Benchmark Evaluator")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/checkpoints/qlora_rsvqa_bigearthnet_pre_adapted_v1",
        help="Path to checkpoint directory containing adapter weights."
    )
    parser.add_argument(
        "--split",
        type=str,
        default="data/manifests/rsvqa_lr_val_split.jsonl",
        help="Path to official evaluation manifest (JSONL)."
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
        help="Optional max sample cap (for smoke tests)."
    )
    parser.add_argument(
        "--output-results",
        type=str,
        default="results/task_7_17_official_rsvqa_evaluation.json",
        help="Path for machine-readable JSON evaluation summary."
    )
    parser.add_argument(
        "--output-predictions",
        type=str,
        default="results/task_7_17_rsvqa_predictions.jsonl",
        help="Path for per-sample predictions JSONL."
    )
    parser.add_argument(
        "--output-integrity",
        type=str,
        default="results/task_7_17_rsvqa_integrity.json",
        help="Path for integrity verification JSON."
    )

    args = parser.parse_args()

    print("==================================================================")
    print(" SATQUERY AI — OFFICIAL RSVQA BENCHMARK EVALUATION HARNESS ")
    print("==================================================================")
    print(f"Checkpoint:       {args.checkpoint}")
    print(f"Evaluation Split: {args.split}")
    print(f"Base Model:       {args.base_model}")
    print(f"Max Samples:      {args.max_samples if args.max_samples else 'ALL'}")
    print("------------------------------------------------------------------")

    evaluator = RSVQAOfficialEvaluator(
        checkpoint_dir=args.checkpoint,
        base_model_id=args.base_model,
    )

    result, predictions, leakage_audit = evaluator.evaluate_manifest(
        manifest_path=args.split,
        max_samples=args.max_samples
    )

    # Recompute metrics independently for cross-verification
    recomputed = recompute_metrics_independently(predictions)
    metric_match = (recomputed["overall_accuracy"] == result.overall_accuracy)

    print("\n------------------------------------------------------------------")
    print(f" EVALUATION SUMMARY: {result.benchmark} ({result.split})")
    print("------------------------------------------------------------------")
    print(f"Overall Accuracy:       {result.overall_accuracy:.2f}% ({result.correct_count}/{result.sample_count})")
    print(f"Macro Average Accuracy: {result.macro_average_accuracy:.2f}%")
    print(f"Unique Images:          {result.unique_image_count}")
    print(f"Warm Median Latency:    {result.latency.get('warm_median_latency_ms', 0):.1f} ms")
    print(f"Valid Output Rate:      {result.valid_output_rate:.2f}%")
    print(f"Independent Recompute:  {recomputed['overall_accuracy']:.2f}% (Match: {metric_match})")
    print(f"Leakage Audit Verdict:  {leakage_audit['verdict']}")
    print("------------------------------------------------------------------")
    print("Per-Question-Type Accuracies:")
    for cat, stats in sorted(result.question_type_metrics.items()):
        print(f"  - {cat:16s}: {stats['accuracy']:6.2f}% ({stats['correct_count']:3d}/{stats['sample_count']:3d}) [{stats['percentage_of_set']:.1f}% of set]")
    print("==================================================================")

    # Persist artifacts
    os.makedirs(os.path.dirname(args.output_results), exist_ok=True)
    os.makedirs(os.path.dirname(args.output_predictions), exist_ok=True)
    os.makedirs(os.path.dirname(args.output_integrity), exist_ok=True)

    result_dict = result.to_dict()
    result_dict["independent_recomputation"] = recomputed
    result_dict["independent_recompute_match"] = metric_match
    result_dict["data_leakage_audit"] = leakage_audit

    with open(args.output_results, "w", encoding="utf-8") as f:
        json.dump(result_dict, f, indent=2)
    print(f"[Artifact] Saved evaluation results to: {args.output_results}")

    with open(args.output_predictions, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[Artifact] Saved predictions to: {args.output_predictions}")

    integrity_artifact = {
        "benchmark": result.benchmark,
        "split": result.split,
        "checkpoint": result.checkpoint,
        "integrity_stats": result.integrity,
        "independent_recomputation": recomputed,
        "independent_recompute_match": metric_match,
        "data_leakage_audit": leakage_audit
    }
    with open(args.output_integrity, "w", encoding="utf-8") as f:
        json.dump(integrity_artifact, f, indent=2)
    print(f"[Artifact] Saved integrity record to: {args.output_integrity}")

    evaluator.unload_model()
    return result


if __name__ == "__main__":
    main()
