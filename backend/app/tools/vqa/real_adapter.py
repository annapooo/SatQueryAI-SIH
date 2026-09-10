import os
import time
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
from PIL import Image

from app.core.logging import logger
from .config import VQAConfig
from .model_adapter import RemoteSensingVQAModel


def _normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Normalize numeric array channel to 0-255 uint8 range."""
    arr = np.asarray(arr, dtype=np.float32)
    min_val, max_val = np.nanmin(arr), np.nanmax(arr)
    if max_val > min_val:
        scaled = (arr - min_val) / (max_val - min_val) * 255.0
    else:
        scaled = np.zeros_like(arr)
    return np.clip(scaled, 0, 255).astype(np.uint8)


def load_and_preprocess_vlm_image(image_path: str) -> Image.Image:
    """
    Safely load standard rasters (PNG/JPG) and GeoTIFFs into an 8-bit RGB PIL Image
    compatible with remote-sensing Vision-Language Models without fabricating spectral data.
    """
    path = Path(image_path)
    if not path.exists():
        raise ValueError(f"[VQA_INVALID_IMAGE] Image file not found at path '{image_path}'.")

    try:
        # Try GeoTIFF / Rasterio loader first if available
        try:
            from app.preprocessing.geotiff import GeoTIFFProcessor
            arr, _ = GeoTIFFProcessor.read_geotiff(path)
        except Exception:
            with Image.open(path) as img:
                arr = np.array(img)

        # Handle grayscale 2D array (H, W) -> (H, W, 3)
        if arr.ndim == 2:
            arr_norm = _normalize_to_uint8(arr)
            return Image.fromarray(np.stack([arr_norm, arr_norm, arr_norm], axis=-1), mode="RGB")

        # Handle 3D array
        elif arr.ndim == 3:
            # If shape is (C, H, W)
            if arr.shape[0] <= 16 and arr.shape[1] > arr.shape[0] and arr.shape[2] > arr.shape[0]:
                if arr.shape[0] >= 3:
                    r = _normalize_to_uint8(arr[0])
                    g = _normalize_to_uint8(arr[1])
                    b = _normalize_to_uint8(arr[2])
                    return Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")
                else:
                    g0 = _normalize_to_uint8(arr[0])
                    return Image.fromarray(np.stack([g0, g0, g0], axis=-1), mode="RGB")
            # If shape is (H, W, C)
            else:
                if arr.shape[2] >= 3:
                    r = _normalize_to_uint8(arr[:, :, 0])
                    g = _normalize_to_uint8(arr[:, :, 1])
                    b = _normalize_to_uint8(arr[:, :, 2])
                    return Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")
                else:
                    g0 = _normalize_to_uint8(arr[:, :, 0])
                    return Image.fromarray(np.stack([g0, g0, g0], axis=-1), mode="RGB")
        else:
            raise ValueError(f"[UNSUPPORTED_MODALITY] Array shape {arr.shape} is not supported for optical VLM inference.")

    except Exception as exc:
        if "UNSUPPORTED_MODALITY" in str(exc) or "VQA_INVALID_IMAGE" in str(exc):
            raise
        raise ValueError(f"[VQA_INVALID_IMAGE] Failed to open/verify image '{image_path}': {str(exc)}")


class RealRemoteSensingVQAModel(RemoteSensingVQAModel):
    """Model-agnostic Real VLM Adapter for PyTorch/Hugging Face remote-sensing models."""

    def __init__(self, config: Optional[VQAConfig] = None) -> None:
        self.config = config or VQAConfig.from_env()
        self.model_name = self.config.model_name
        super().__init__(model_id=self.config.model_name, device=self.config.device)
        self.is_loaded: bool = False
        self.model: Any = None
        self.processor: Any = None
        self._load_error: Optional[Dict[str, str]] = None

    def load(self) -> None:
        """Load pretrained model and processor weights if dependencies and weights are accessible."""
        if self.is_loaded and self.model is not None and self.processor is not None:
            return

        if self.config.mock_mode:
            self.is_loaded = False
            self._load_error = {
                "code": "VQA_CONFIG_ERROR",
                "message": "Real model adapter loaded while MOCK_MODE is enabled in environment.",
            }
            return

        logger.info(f"Loading VQA model '{self.config.model_name}' on {self.config.device}...")
        load_start = time.perf_counter()

        try:
            import torch
            try:
                from transformers import AutoProcessor, AutoModelForImageTextToText as AutoModelForVLM
            except ImportError:
                from transformers import AutoProcessor, AutoModelForVision2Seq as AutoModelForVLM
        except ImportError as exc:
            self.is_loaded = False
            self._load_error = {
                "code": "VQA_MODEL_UNAVAILABLE",
                "message": (
                    f"Required ML dependencies ('torch' or 'transformers') are not installed: {str(exc)}. "
                    "Please install torch and transformers to use the real VLM adapter."
                ),
            }
            return

        try:
            processor_id = self.config.processor_name or self.config.model_name
            self.processor = AutoProcessor.from_pretrained(processor_id)

            # Precision selection
            if self.config.device != "cpu":
                if self.config.dtype == "float16":
                    torch_dtype = torch.float16
                elif self.config.dtype == "bfloat16":
                    torch_dtype = torch.bfloat16
                else:
                    torch_dtype = torch.float32
            else:
                torch_dtype = torch.float32

            self.model = AutoModelForVLM.from_pretrained(
                self.config.model_name,
                torch_dtype=torch_dtype,
                device_map=self.config.device if self.config.device != "cpu" else None,
            )

            if self.config.device == "cpu":
                self.model.to("cpu")

            self.model.eval()
            self.is_loaded = True
            self._load_error = None
            load_sec = time.perf_counter() - load_start
            logger.info(f"VQA model '{self.config.model_name}' successfully loaded in {load_sec:.2f}s.")
        except Exception as exc:
            self.is_loaded = False
            self._load_error = {
                "code": "VQA_MODEL_UNAVAILABLE",
                "message": f"Unable to load pretrained model '{self.config.model_name}': {str(exc)}",
            }
            logger.error(f"Failed to load VQA model '{self.config.model_name}': {str(exc)}")

    def answer(self, image_path: str, question: str) -> Dict[str, Any]:
        """Perform real VLM inference on the provided image and question.

        Returns:
            Dict containing answer, metadata, confidence, evidence or raises structured error.
        """
        if not self.is_loaded and self._load_error is None:
            self.load()

        if not self.is_loaded or self.model is None or self.processor is None:
            err = self._load_error or {
                "code": "VQA_MODEL_UNAVAILABLE",
                "message": f"Real VLM model '{self.config.model_name}' is not loaded.",
            }
            raise RuntimeError(f"[{err['code']}] {err['message']}")

        logger.info(f"VQA inference started | Question: '{question}' | Image: '{image_path}'")
        start_time = time.perf_counter()

        # Preprocess satellite image safely
        rgb_image = load_and_preprocess_vlm_image(image_path)

        # Format grounded prompt
        prompt = self.config.prompt_template.format(question=question)

        try:
            import torch

            inputs = self.processor(images=rgb_image, text=prompt, return_tensors="pt")
            if self.config.device != "cpu":
                inputs = {k: v.to(self.config.device) for k, v in inputs.items()}

            with torch.no_grad():
                generate_ids = self.model.generate(**inputs, max_new_tokens=self.config.max_new_tokens)

            answer_tokens = generate_ids[0][inputs["input_ids"].shape[1] :]
            answer_text = self.processor.decode(answer_tokens, skip_special_tokens=True).strip()

            inference_duration_sec = time.perf_counter() - start_time
            logger.info(
                f"VQA inference completed in {inference_duration_sec:.2f}s | "
                f"Answer: '{answer_text}'"
            )

            return {
                "answer": answer_text,
                "metadata": {
                    "model": self.config.model_name,
                    "model_name": self.config.model_name,
                    "mode": "real",
                    "device": self.config.device,
                    "dtype": self.config.dtype,
                    "is_loaded": True,
                    "confidence_type": "not_provided",
                    "inference_duration_seconds": round(inference_duration_sec, 2),
                },
                "confidence": None,
                "evidence": [f"Visual reasoning via remote-sensing VLM ({self.config.model_name})."],
            }
        except Exception as exc:
            inference_duration_sec = time.perf_counter() - start_time
            logger.error(f"VQA inference failed after {inference_duration_sec:.2f}s: {str(exc)}")
            raise RuntimeError(f"[VQA_INFERENCE_ERROR] Real VLM inference failed: {str(exc)}")
