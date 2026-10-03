"""
SatQuery AI — Evaluation Harness Common Modules
"""

from eval.common.manifest import ManifestAuditor, load_manifest, compute_file_sha256
from eval.common.metrics import compute_vqa_metrics, BenchmarkResult
from eval.common.integrity import verify_inference_integrity, recompute_metrics_independently
from eval.common.protocol import EvaluationProtocol, capture_runtime_environment

__all__ = [
    "ManifestAuditor",
    "load_manifest",
    "compute_file_sha256",
    "compute_vqa_metrics",
    "BenchmarkResult",
    "verify_inference_integrity",
    "recompute_metrics_independently",
    "EvaluationProtocol",
    "capture_runtime_environment",
]
