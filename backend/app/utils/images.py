import io
import base64
import numpy as np
from PIL import Image
from typing import Union
from pathlib import Path


def load_image_rgb(image_path: Union[str, Path]) -> Image.Image:
    """Load an image and convert it to RGB mode."""
    with Image.open(image_path) as img:
        return img.convert("RGB")


def encode_image_base64(image_input: Union[Image.Image, np.ndarray, bytes]) -> str:
    """Encode an image as base64 string."""
    if isinstance(image_input, Image.Image):
        buffered = io.BytesIO()
        image_input.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")
    elif isinstance(image_input, np.ndarray):
        img = Image.fromarray(image_input)
        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")
    elif isinstance(image_input, bytes):
        return base64.b64encode(image_input).decode("utf-8")
    raise ValueError("Unsupported image type for base64 encoding")
