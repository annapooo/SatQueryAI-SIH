from typing import Dict, Any, List


def generate_change_mask_metadata(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Generate visual overlay metadata for frontend change detection display."""
    return {
        "color_map": {
            "no_change": "#00000000",
            "vegetation_loss": "#ef4444",
            "urban_gain": "#3b82f6",
            "water_variation": "#06b6d4"
        },
        "statistics": metrics
    }
