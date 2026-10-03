"""
SatQuery AI — Metric Computation and Normalization Module
Computes overall accuracy, per-question-type statistics, macro averages,
and standardized normalized metric representations for the evaluation harness.
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict


@dataclass
class CategoryMetric:
    category: str
    sample_count: int
    correct_count: int
    accuracy: float
    percentage_of_set: float


@dataclass
class NormalizedMetric:
    raw_metric: float
    raw_metric_name: str
    normalized_score: Optional[float]
    normalization_status: str
    min_reference: Optional[float]
    max_reference: Optional[float]
    notes: str


@dataclass
class BenchmarkResult:
    benchmark: str
    split: str
    checkpoint: str
    overall_accuracy: float
    question_type_metrics: Dict[str, Dict[str, Any]]
    macro_average_accuracy: float
    sample_count: int
    correct_count: int
    unique_image_count: int
    valid_output_rate: float
    empty_output_rate: float
    malformed_output_rate: float
    latency: Dict[str, Any]
    integrity: Dict[str, Any]
    protocol: Dict[str, Any]
    normalized_metrics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_vqa_metrics(
    predictions: List[Dict[str, Any]],
    benchmark_name: str = "RSVQA",
    split_name: str = "rsvqa_lr_val_split",
    checkpoint_name: str = "qlora_rsvqa_bigearthnet_pre_adapted_v1",
    latency_stats: Optional[Dict[str, Any]] = None,
    integrity_stats: Optional[Dict[str, Any]] = None,
    protocol_info: Optional[Dict[str, Any]] = None,
    unique_images: int = 0
) -> BenchmarkResult:
    """
    Computes overall accuracy, per-category breakdown, macro average,
    and returns a structured BenchmarkResult.
    """
    total = len(predictions)
    if total == 0:
        raise ValueError("Cannot compute metrics on empty predictions list.")

    correct_total = 0
    empty_count = 0
    malformed_count = 0
    cat_stats: Dict[str, Dict[str, int]] = {}

    for p in predictions:
        pred_norm = p.get("normalized_prediction", "")
        gt_norm = p.get("ground_truth", "")
        raw_pred = p.get("raw_prediction", "")
        q_type = p.get("question_type", "unknown")

        if not raw_pred:
            empty_count += 1
        elif len(raw_pred) > 60:
            malformed_count += 1

        is_correct = (pred_norm == gt_norm)
        if is_correct:
            correct_total += 1

        if q_type not in cat_stats:
            cat_stats[q_type] = {"correct": 0, "total": 0}
        cat_stats[q_type]["total"] += 1
        if is_correct:
            cat_stats[q_type]["correct"] += 1

    overall_acc = round((correct_total / float(total)) * 100.0, 2)
    valid_output_rate = round(((total - empty_count - malformed_count) / float(total)) * 100.0, 2)
    empty_output_rate = round((empty_count / float(total)) * 100.0, 2)
    malformed_output_rate = round((malformed_count / float(total)) * 100.0, 2)

    question_type_metrics: Dict[str, Dict[str, Any]] = {}
    cat_accuracies: List[float] = []

    for cat in sorted(cat_stats.keys()):
        c_tot = cat_stats[cat]["total"]
        c_cor = cat_stats[cat]["correct"]
        c_acc = round((c_cor / float(c_tot)) * 100.0, 2) if c_tot > 0 else 0.0
        c_pct = round((c_tot / float(total)) * 100.0, 2)
        question_type_metrics[cat] = {
            "category": cat,
            "sample_count": c_tot,
            "correct_count": c_cor,
            "accuracy": c_acc,
            "percentage_of_set": c_pct
        }
        cat_accuracies.append(c_acc)

    macro_avg = round(sum(cat_accuracies) / float(len(cat_accuracies)), 2) if cat_accuracies else 0.0

    # Normalized representation (evaluation harness standard)
    # Per implementation plan requirement: Raw accuracy is preserved exactly.
    # Cross-benchmark composite score remains 'pending' until all specialists (VRSBench, CDVQA, BigEarthNet-MM)
    # are evaluated, preventing fabricated normalization ranges.
    normalized_metrics = {
        "overall_accuracy": {
            "raw_metric": overall_acc,
            "raw_metric_name": "exact_match_accuracy_percent",
            "normalized_score": round(overall_acc / 100.0, 4),
            "normalization_status": "unit_interval_scaled",
            "min_reference": 0.0,
            "max_reference": 100.0,
            "notes": "Direct unit-interval projection [0.0, 1.0] of raw accuracy percent."
        },
        "composite_benchmark_score": {
            "raw_metric": overall_acc,
            "raw_metric_name": "rsvqa_overall_accuracy",
            "normalized_score": None,
            "normalization_status": "PENDING_CROSS_BENCHMARK_SYNTHESIS",
            "min_reference": None,
            "max_reference": None,
            "notes": "Cross-specialist composite normalization requires VRSBench, CDVQA, and BigEarthNet-MM evaluators."
        }
    }

    return BenchmarkResult(
        benchmark=benchmark_name,
        split=split_name,
        checkpoint=checkpoint_name,
        overall_accuracy=overall_acc,
        question_type_metrics=question_type_metrics,
        macro_average_accuracy=macro_avg,
        sample_count=total,
        correct_count=correct_total,
        unique_image_count=unique_images,
        valid_output_rate=valid_output_rate,
        empty_output_rate=empty_output_rate,
        malformed_output_rate=malformed_output_rate,
        latency=latency_stats or {},
        integrity=integrity_stats or {},
        protocol=protocol_info or {},
        normalized_metrics=normalized_metrics
    )
