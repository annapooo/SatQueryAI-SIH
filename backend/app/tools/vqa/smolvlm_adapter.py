import os
import time
from pathlib import Path
from typing import Any, Dict, Optional
from PIL import Image

from app.core.logging import logger
from .config import VQAConfig
from .model_adapter import RemoteSensingVQAModel
from .real_adapter import load_and_preprocess_vlm_image


class SmolVLMRemoteSensingVQAModel(RemoteSensingVQAModel):
    """
    Lightweight, CPU-friendly Real Vision-Language Model adapter for local Remote-Sensing VQA.
    Uses HuggingFaceTB/SmolVLM-256M-Instruct with lazy weight loading and zero spectral fabrication.
    """

    def __init__(self, config: Optional[VQAConfig] = None) -> None:
        self.config = config or VQAConfig.from_env()
        self.model_name = self.config.model_name
        super().__init__(model_id=self.config.model_name, device=self.config.device)
        self.is_loaded: bool = False
        self.model: Any = None
        self.processor: Any = None
        self._load_error: Optional[Dict[str, str]] = None

    def load(self) -> None:
        """Load pretrained SmolVLM model and processor weights if dependencies and weights are accessible."""
        if self.is_loaded and self.model is not None and self.processor is not None:
            return

        if self.config.mock_mode:
            self.is_loaded = False
            self._load_error = {
                "code": "VQA_CONFIG_ERROR",
                "message": "Real SmolVLM adapter loaded while MOCK_MODE is enabled in environment.",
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
                    "Please install torch and transformers to use the SmolVLM VQA adapter."
                ),
            }
            return

        try:
            processor_id = self.config.processor_name or self.config.model_name
            self.processor = AutoProcessor.from_pretrained(processor_id)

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
                "message": f"Unable to load pretrained SmolVLM model '{self.config.model_name}': {str(exc)}",
            }
            logger.error(f"Failed to load VQA model '{self.config.model_name}': {str(exc)}")

    def answer(self, image_path: str, question: str) -> Dict[str, Any]:
        """Perform real SmolVLM inference on the provided satellite image and question.

        Returns:
            Dict containing answer, metadata, confidence (None), and visual evidence.
        """
        if not self.is_loaded and self._load_error is None:
            self.load()

        if not self.is_loaded or self.model is None or self.processor is None:
            err = self._load_error or {
                "code": "VQA_MODEL_UNAVAILABLE",
                "message": f"SmolVLM model '{self.config.model_name}' is not loaded.",
            }
            raise RuntimeError(f"[{err['code']}] {err['message']}")

        logger.info(f"VQA inference started | Question: '{question}' | Image: '{image_path}'")
        start_time = time.perf_counter()

        # Preprocess satellite image safely (PNG, JPG, TIFF, GeoTIFF)
        rgb_image = load_and_preprocess_vlm_image(image_path)

        # Format grounded prompt
        prompt_text = self.config.prompt_template.format(question=question)

        try:
            import torch

            # Use processor chat template if supported
            if hasattr(self.processor, "apply_chat_template"):
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ]
                formatted_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
                inputs = self.processor(text=formatted_prompt, images=[rgb_image], return_tensors="pt")
            else:
                inputs = self.processor(text=prompt_text, images=rgb_image, return_tensors="pt")

            if self.config.device != "cpu":
                inputs = {k: v.to(self.config.device) for k, v in inputs.items()}

            with torch.no_grad():
                generate_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_new_tokens,
                    do_sample=False,
                )

            # Trim input prompt tokens from output sequence
            input_length = inputs["input_ids"].shape[1]
            answer_tokens = generate_ids[0][input_length:]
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
                    "backend": "smolvlm",
                    "mode": "real",
                    "device": self.config.device,
                    "dtype": self.config.dtype,
                    "is_loaded": True,
                    "confidence_type": "not_provided",
                    "inference_duration_seconds": round(inference_duration_sec, 2),
                },
                "confidence": None,
                "evidence": [f"Visual reasoning via lightweight local VLM ({self.config.model_name})."],
            }
        except Exception as exc:
            inference_duration_sec = time.perf_counter() - start_time
            logger.error(f"VQA inference failed after {inference_duration_sec:.2f}s: {str(exc)}")
            raise RuntimeError(f"[VQA_INFERENCE_ERROR] SmolVLM inference failed: {str(exc)}")
