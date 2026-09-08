from typing import Tuple
import numpy as np
from PIL import Image


def align_image_pair(img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Ensure two images have matching spatial dimensions via resizing."""
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    if (h1, w1) == (h2, w2):
        return img1, img2
    
    # Resize img2 to match img1 dimensions
    pil_img2 = Image.fromarray(img2)
    resized_img2 = pil_img2.resize((w1, h1), Image.Resampling.BILINEAR)
    return img1, np.array(resized_img2)
