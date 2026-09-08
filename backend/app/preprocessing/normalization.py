import numpy as np


def normalize_image(arr: np.ndarray, target_range: str = "0-1") -> np.ndarray:
    """Normalize multi-channel array to 0-1 or 0-255 range."""
    arr = arr.astype(np.float32)
    min_val = np.min(arr)
    max_val = np.max(arr)
    
    if max_val > min_val:
        norm = (arr - min_val) / (max_val - min_val)
    else:
        norm = np.zeros_like(arr)
        
    if target_range == "0-255":
        return (norm * 255).astype(np.uint8)
    return norm
