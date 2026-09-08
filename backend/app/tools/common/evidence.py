from typing import Dict, Any, List, Optional


def format_evidence(
    visual_artifacts: Optional[List[str]] = None,
    bounding_boxes: Optional[List[Dict[str, Any]]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    key_observations: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Structure evidence data payload."""
    return {
        "visual_artifacts": visual_artifacts or [],
        "bounding_boxes": bounding_boxes or [],
        "metrics": metrics or {},
        "key_observations": key_observations or [],
    }
