"""
SatQuery AI - Remote Sensing Image and Sample Validation Module
"""

import os
from typing import Dict, Any, Tuple, Optional
import numpy as np
from PIL import Image

from .schema import VQASample


def validate_image_file(image_path: str, expected_bands: Optional[list] = None) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """
    Validates that an image file on disk exists, is uncorrupted, and has valid dimensions and channels.
    
    Returns:
        (is_valid, error_message, metadata_dict)
    """
    if not os.path.exists(image_path):
        return False, f"Image file does not exist: {image_path}", {}

    try:
        with Image.open(image_path) as img:
            # Check basic PIL properties
            width, height = img.size
            if width <= 0 or height <= 0:
                return False, f"Invalid image dimensions: {width}x{height}", {}

            mode = img.mode
            bands = img.getbands()
            num_channels = len(bands)

            # Load into numpy array to verify byte stream integrity
            arr = np.array(img)
            if arr.size == 0:
                return False, "Image array is empty", {}

            dtype_str = str(arr.dtype)
            if np.isnan(arr).any():
                return False, "Image array contains NaN values", {}
            if np.isinf(arr).any():
                return False, "Image array contains Inf values", {}

            metadata = {
                "dimensions": [width, height],
                "channels": num_channels,
                "mode": mode,
                "dtype": dtype_str,
                "min_val": float(arr.min()),
                "max_val": float(arr.max())
            }
            return True, None, metadata

    except Exception as e:
        return False, f"Failed to open or decode image: {str(e)}", {}


def validate_sample(sample: VQASample) -> Tuple[bool, Optional[str]]:
    """
    Validates the full integrity of a normalized VQASample instance.
    
    Checks:
    - Non-empty sample_id, patch_id, dataset, split
    - Non-empty question and answer fields
    - Validity of underlying image file
    - Consistency of image dimensions with sample metadata
    """
    if not sample.sample_id:
        return False, "sample_id is empty"
    if not sample.patch_id:
        return False, "patch_id is empty"
    if not sample.dataset:
        return False, "dataset is empty"
    if sample.split not in ["train", "validation", "test"]:
        return False, f"Invalid split: {sample.split}"

    if not sample.question or len(sample.question.strip()) == 0:
        return False, "question is empty"
    if not sample.original_question or len(sample.original_question.strip()) == 0:
        return False, "original_question is empty"
    if not sample.original_answer or len(sample.original_answer.strip()) == 0:
        return False, "original_answer is empty"
    if not sample.normalized_answer or len(sample.normalized_answer.strip()) == 0:
        return False, "normalized_answer is empty"

    # Image file validation
    is_valid, err, meta = validate_image_file(sample.image_path)
    if not is_valid:
        return False, f"Image validation failed: {err}"

    # Verify metadata dimension consistency
    if sample.metadata.dimensions != meta["dimensions"]:
        return False, f"Dimension mismatch: metadata says {sample.metadata.dimensions}, image is {meta['dimensions']}"

    return True, None
