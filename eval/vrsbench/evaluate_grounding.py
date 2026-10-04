"""
SatQuery AI — VRSBench Visual Grounding Evaluation CLI
Task 7.19 — Text-Guided Grounding

Usage:
  python -m eval.vrsbench.evaluate_grounding \
      --checkpoint outputs/checkpoints/qlora_vrsbench_grounding_v1 \
      --split data/manifests/vrsbench_grounding_dev_split.jsonl
"""

import os
import sys
import json
import argparse
from typing import Optional, Dict, Any, List

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath("."))

from eval.vrsbench.grounding_evaluator import VRSBenchGroundingEvaluator, BASE_MODEL_ID
from eval.vrsbench.grounding_protocol import compute_grounding_metrics, compute_iou
from eval.common.manifest import compute_file_sha256, load_manifest


def recompute_grounding_metrics_independently(predictions_path: str) -> Dict[str, Any]:
    """
    Independently reads the saved prediction JSONL file from disk
    and recomputes IoU, Accuracy@0.5, Accuracy@0.7 from scratch.
    """
    if not os.path.exists(predictions_path):
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

    records = []
    with open(predictions_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    metrics = compute_grounding_metrics(records)
    return {
        "sample_count": len(records),
        "metrics": metrics
    }


def main():
    parser = argparse.ArgumentParser(description="Official VRSBench Grounding Evaluator")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/checkpoints/qlora_vrsbench_grounding_v1",
        help="Path to LoRA checkpoint directory (or None for zero-shot base model)."
    )
    parser.add_argument(
        "--split",
        type=str,
        default="data/manifests/vrsbench_grounding_dev_split.jsonl",
        help="Path to evaluation manifest (JSONL)."
    )
    parser.add_argument(
        "--train-manifest",
        type=str,
        default="data/manifests/vrsbench_grounding_train_split.jsonl",
        help="Optional path to training manifest for leakage auditing."
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=BASE_MODEL_ID,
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
        default="results/task_7_19_vrsbench_grounding_evaluation.json",
        help="Path for machine-readable JSON evaluation summary."
    )
    parser.add_argument(
        "--output-predictions",
        type=str,
        default="results/task_7_19_vrsbench_grounding_predictions.jsonl",
        help="Path for per-sample predictions JSONL."
    )
    parser.add_argument(
        "--output-integrity",
        type=str,
        default="results/task_7_19_vrsbench_grounding_integrity.json",
        help="Path for verification integrity certificate."
    )

    args = parser.parse_args()

    print("==================================================================")
    print(" SATQUERY AI — TASK 7.19: VRSBench GROUNDING EVALUATION ")
    print("==================================================================")
    print(f"Checkpoint:      {args.checkpoint}")
    print(f"Eval Split:      {args.split}")
    print(f"Base Model:      {args.base_model}")
    print(f"Max Samples:     {args.max_samples}")

    os.makedirs(os.path.dirname(args.output_results) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.output_predictions) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.output_integrity) or ".", exist_ok=True)

    # 1. Instantiate Evaluator
    evaluator = VRSBenchGroundingEvaluator(
        checkpoint_dir=args.checkpoint,
        base_model_id=args.base_model
    )

    # 2. Run Evaluation
    eval_result = evaluator.evaluate_manifest(
        manifest_path=args.split,
        max_samples=args.max_samples
    )

    predictions = eval_result.pop("predictions")

    # 3. Save Predictions JSONL
    print(f"[Evaluation] Saving {len(predictions)} predictions to {args.output_predictions}...")
    with open(args.output_predictions, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # Compute predictions file hash
    preds_sha256 = compute_file_sha256(args.output_predictions)
    eval_result["predictions_file"] = args.output_predictions
    eval_result["predictions_sha256"] = preds_sha256

    # 4. Independent Metric Recomputation
    print("[Evaluation] Executing Independent Metric Recomputation from saved disk records...")
    independent_recomputed = recompute_grounding_metrics_independently(args.output_predictions)

    in_memory_metrics = eval_result["metrics"]
    disk_metrics = independent_recomputed["metrics"]

    # Verify numerical agreement within 1e-4
    iou_diff = abs(in_memory_metrics["mean_iou"] - disk_metrics["mean_iou"])
    acc_diff = abs(in_memory_metrics["accuracy_at_0_5"] - disk_metrics["accuracy_at_0_5"])
    assert iou_diff < 1e-4, f"Mismatch in Mean IoU: {in_memory_metrics['mean_iou']} vs {disk_metrics['mean_iou']}"
    assert acc_diff < 1e-4, f"Mismatch in Accuracy@0.5: {in_memory_metrics['accuracy_at_0_5']} vs {disk_metrics['accuracy_at_0_5']}"
    print(f"[Evaluation] Independent metric recomputation: PERFECT AGREEMENT (diff={max(iou_diff, acc_diff):.6f}).")

    # 5. Leakage Verification
    leakage_passed = True
    leakage_details = {"status": "SKIPPED", "train_overlap_count": 0}
    if args.train_manifest and os.path.exists(args.train_manifest):
        train_records = load_manifest(args.train_manifest)
        train_imgs = set(r["image_id"] for r in train_records)
        eval_imgs = set(p["image_id"] for p in predictions)
        leakage = train_imgs.intersection(eval_imgs)
        leakage_passed = (len(leakage) == 0)
        leakage_details = {
            "status": "PASS" if leakage_passed else "FAIL",
            "train_images_count": len(train_imgs),
            "eval_images_count": len(eval_imgs),
            "overlap_count": len(leakage),
            "overlapping_images": list(leakage)
        }
        assert leakage_passed, f"FATAL DATA LEAKAGE: {leakage}"
        print(f"[Evaluation] Leakage Check: PASS (0 overlap across {len(train_imgs)} train and {len(eval_imgs)} eval images).")

    # 6. Checkpoint Reload Verification
    print("[Evaluation] Verifying Checkpoint Reloadability...")
    reload_passed = True
    try:
        from peft import PeftModel
        reloaded = PeftModel.from_pretrained(evaluator.model.base_model, args.checkpoint)
        del reloaded
        print("[Evaluation] Checkpoint Reload: PASS")
    except Exception as e:
        print(f"[Evaluation] Checkpoint Reload failed: {e}")
        reload_passed = False

    # 7. Save Evaluation Results
    print(f"[Evaluation] Saving evaluation summary to {args.output_results}...")
    with open(args.output_results, "w", encoding="utf-8") as f:
        json.dump(eval_result, f, indent=2)

    # 8. Save Integrity Report
    integrity_data = {
        "task": "Task 7.19 — VRSBench Single-Image Text-Guided Grounding",
        "checkpoint": args.checkpoint,
        "evaluation_manifest": args.split,
        "predictions_file": args.output_predictions,
        "predictions_sha256": preds_sha256,
        "sample_count": len(predictions),
        "unique_images": eval_result["unique_images"],
        "leakage_audit": leakage_details,
        "checkpoint_reload": "PASS" if reload_passed else "FAIL",
        "independent_recomputation": "PASS",
        "metrics_recomputed": disk_metrics,
        "metrics_evaluator": in_memory_metrics,
        "timing": eval_result["timing"]
    }
    with open(args.output_integrity, "w", encoding="utf-8") as f:
        json.dump(integrity_data, f, indent=2)
    print(f"[Evaluation] Saved integrity report to {args.output_integrity}")

    # Summary Display
    print("==================================================================")
    print(" EVALUATION RESULTS SUMMARY ")
    print("==================================================================")
    print(f"Total Samples:          {eval_result['total_samples']}")
    print(f"Unique Images:          {eval_result['unique_images']}")
    print(f"Valid Predictions:      {in_memory_metrics['valid_samples']} ({in_memory_metrics['valid_prediction_rate']*100:.1f}%)")
    print(f"Malformed Predictions:  {in_memory_metrics['total_samples'] - in_memory_metrics['valid_samples']} ({in_memory_metrics['malformed_prediction_rate']*100:.1f}%)")
    print(f"Accuracy@0.5:           {in_memory_metrics['accuracy_at_0_5']*100:.2f}%")
    print(f"Accuracy@0.7:           {in_memory_metrics['accuracy_at_0_7']*100:.2f}%")
    print(f"Mean IoU:               {in_memory_metrics['mean_iou']*100:.2f}%")
    print(f"Median IoU:             {in_memory_metrics['median_iou']*100:.2f}%")
    print(f"Cumulative IoU:         {in_memory_metrics['cumulative_iou']*100:.2f}%")
    print(f"Cold-Start Latency:     {eval_result['timing']['cold_start_latency_ms']:.1f} ms")
    print(f"Warm Median Latency:    {eval_result['timing']['warm_median_latency_ms']:.1f} ms")
    print(f"Warm Mean Latency:      {eval_result['timing']['warm_mean_latency_ms']:.1f} ms")
    print(f"Total Time:             {eval_result['timing']['total_wall_seconds']:.1f} s")
    print("==================================================================")


if __name__ == "__main__":
    main()
