from typing import Dict, Any, Optional


def generate_change_mask_metadata(
    metrics: Dict[str, Any],
    mask_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate visual overlay metadata for frontend change detection display."""
    metadata = {
        "color_map": {
            "no_change": "#00000000",
            "changed": "#ef4444",
        },
        "statistics": metrics
    }
    if mask_path:
        metadata["mask_path"] = mask_path
    return metadata
