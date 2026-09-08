import numpy as np
from typing import Tuple


def fuse_optical_sar_arrays(optical: np.ndarray, sar: np.ndarray) -> np.ndarray:
    """Fuse 3-channel optical and 1-channel SAR into a 4-channel composite or intensity overlay."""
    if len(sar.shape) == 2:
        sar_expanded = np.expand_dims(sar, axis=-1)
    else:
        sar_expanded = sar
    
    # If spatial dimensions match, stack along channel dimension
    if optical.shape[:2] == sar_expanded.shape[:2]:
        return np.concatenate([optical, sar_expanded], axis=-1)
    return optical
