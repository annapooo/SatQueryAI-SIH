import numpy as np
from typing import Dict, Any


def extract_sar_features(sar_array: np.ndarray) -> Dict[str, Any]:
    """Extract backscatter statistics from SAR array."""
    mean_backscatter = float(np.mean(sar_array)) if sar_array.size > 0 else 0.0
    std_backscatter = float(np.std(sar_array)) if sar_array.size > 0 else 0.0
    return {
        "mean_backscatter_db": round(mean_backscatter, 2),
        "std_backscatter": round(std_backscatter, 2),
    }


def extract_optical_features(optical_array: np.ndarray) -> Dict[str, Any]:
    """Extract color/spectral statistics from optical array."""
    mean_intensity = float(np.mean(optical_array)) if optical_array.size > 0 else 0.0
    return {
        "mean_optical_intensity": round(mean_intensity, 2)
    }
