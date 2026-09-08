import numpy as np


def detect_modality(arr: np.ndarray) -> str:
    """Heuristic to detect if an image is single-band SAR, multi-band Optical, or Multispectral."""
    if len(arr.shape) == 2 or (len(arr.shape) == 3 and arr.shape[2] == 1):
        return "SAR_OR_GRAYSCALE"
    elif len(arr.shape) == 3 and arr.shape[2] in [3, 4]:
        return "OPTICAL_RGB"
    elif len(arr.shape) == 3 and arr.shape[2] > 4:
        return "MULTISPECTRAL"
    return "UNKNOWN"
