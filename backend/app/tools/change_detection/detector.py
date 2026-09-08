from pathlib import Path
from typing import Dict, Any, Optional
from uuid import uuid4

import numpy as np
from PIL import Image

from app.models.base import BaseRemoteSensingModel
from app.preprocessing.alignment import align_image_pair
from app.preprocessing.loader import ImageLoader
from app.preprocessing.normalization import normalize_image
from app.core.config import settings


class ChangeDetector(BaseRemoteSensingModel):
    """Classical pixel-difference change detection engine."""

    def __init__(
        self,
        model_id: str = "classical-pixel-difference",
        device: str = "cpu",
        threshold: float = 0.1,
        output_dir: Optional[str] = None,
    ):
        super().__init__(model_id, device)
        self.threshold = threshold
        self.output_dir = Path(output_dir) if output_dir else settings.OUTPUT_DIR
        self.is_loaded = True

    def load(self) -> None:
        self.is_loaded = True

    def predict(self, query: str, img_t1: str, img_t2: str) -> Dict[str, Any]:
        image_t1, _ = ImageLoader.load(img_t1)
        image_t2, _ = ImageLoader.load(img_t2)

        # Independent min-max normalization can hide global radiometric changes;
        # this is a known limitation of the Phase 1 pixel-difference approach.
        normalized_t1 = normalize_image(image_t1)
        normalized_t2 = normalize_image(image_t2)
        comparable_t1 = self._to_comparable_channel(normalized_t1)
        comparable_t2 = self._to_comparable_channel(normalized_t2)
        aligned_t1, aligned_t2 = align_image_pair(comparable_t1, comparable_t2)

        comparable_t1 = aligned_t1
        comparable_t2 = aligned_t2
        difference = np.abs(comparable_t1 - comparable_t2)
        change_mask = (difference >= self.threshold).astype(np.uint8) * 255

        height, width = change_mask.shape
        total_pixels = int(change_mask.size)
        changed_pixels = int(np.count_nonzero(change_mask))
        changed_area_percentage = (changed_pixels / total_pixels * 100.0) if total_pixels else 0.0
        mean_difference = float(np.mean(difference)) if difference.size else 0.0

        self.output_dir.mkdir(parents=True, exist_ok=True)
        unique_id = uuid4().hex
        mask_path = self.output_dir / f"change_mask_{Path(img_t1).stem}_{Path(img_t2).stem}_{unique_id}.png"
        Image.fromarray(change_mask, mode="L").save(mask_path)

        threshold = max(float(self.threshold), np.finfo(np.float32).eps)
        mean_difference_signal = min(max(mean_difference / threshold, 0.0), 1.0)
        changed_pixel_proportion = changed_pixels / total_pixels if total_pixels else 0.0
        confidence = min(max((mean_difference_signal + changed_pixel_proportion) / 2.0, 0.0), 1.0)
        change_description = (
            f"Detected pixel-level changes in {changed_area_percentage:.2f}% of the "
            f"aligned image area ({changed_pixels} of {total_pixels} pixels)."
            if changed_pixels
            else "No pixel-level changes exceeded the configured threshold."
        )

        return {
            "answer": change_description,
            "confidence": confidence,
            "metrics": {
                "changed_pixels": changed_pixels,
                "total_pixels": total_pixels,
                "changed_area_percentage": round(changed_area_percentage, 4),
                "mean_difference": round(mean_difference, 6),
                "threshold": self.threshold,
                "mask_shape": [height, width],
            },
            "observations": [
                "Images were loaded, normalized, aligned, and compared using pixel differences.",
                "The change mask contains binary changed and unchanged pixels.",
            ],
            "change_mask": str(mask_path),
        }

    @staticmethod
    def _to_comparable_channel(image: np.ndarray) -> np.ndarray:
        """Reduce grayscale and multi-channel arrays to one comparable channel."""
        if image.ndim == 2:
            return image
        if image.ndim == 3 and image.shape[2] == 1:
            return image[:, :, 0]
        if image.ndim == 3:
            return np.mean(image, axis=2, dtype=np.float32)
        raise ValueError(f"Unsupported image array shape: {image.shape}")
