import os
from typing import Any, Dict, Optional
from .config import VQAConfig
from .model_adapter import RemoteSensingVQAModel


class RealRemoteSensingVQAModel(RemoteSensingVQAModel):
    """Model-agnostic Real VLM Adapter for PyTorch/Hugging Face remote-sensing models."""

    def __init__(self, config: Optional[VQAConfig] = None) -> None:
        self.config = config or VQAConfig.from_env()
        self.is_loaded: bool = False
        self.model: Any = None
        self.processor: Any = None
        self._load_error: Optional[Dict[str, str]] = None

    def load(self) -> None:
        """Load pretrained model and processor weights if dependencies and weights are accessible."""
        if self.config.mock_mode:
            self.is_loaded = False
            self._load_error = {
                "code": "VQA_CONFIG_ERROR",
                "message": "Real model adapter loaded while MOCK_MODE is enabled.",
            }
            return

        try:
            import torch
            from transformers import AutoModelForVision2Seq, AutoProcessor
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

            torch_dtype = torch.float16 if self.config.dtype == "float16" else torch.float32
            self.model = AutoModelForVision2Seq.from_pretrained(
                self.config.model_name,
                torch_dtype=torch_dtype,
                device_map=self.config.device if self.config.device != "cpu" else None,
            )

            if self.config.device == "cpu":
                self.model.to("cpu")

            self.model.eval()
            self.is_loaded = True
            self._load_error = None
        except Exception as exc:
            self.is_loaded = False
            self._load_error = {
                "code": "VQA_MODEL_UNAVAILABLE",
                "message": f"Unable to load pretrained model '{self.config.model_name}': {str(exc)}",
            }

    def answer(self, image_path: str, question: str) -> Dict[str, Any]:
        """Perform real VLM inference on the provided image and question.

        Returns:
            Dict containing answer, metadata, confidence, evidence or raises structured error.
        """
        if not self.is_loaded or self.model is None or self.processor is None:
            err = self._load_error or {
                "code": "VQA_MODEL_UNAVAILABLE",
                "message": f"Real VLM model '{self.config.model_name}' is not loaded.",
            }
            raise RuntimeError(f"[{err['code']}] {err['message']}")

        if not os.path.exists(image_path):
            raise ValueError(f"[VQA_INVALID_IMAGE] Image file not found at path '{image_path}'.")

        try:
            from PIL import Image

            img = Image.open(image_path)

            if img.mode not in ("RGB", "L", "RGBA"):
                raise ValueError(
                    f"[UNSUPPORTED_MODALITY] Image mode '{img.mode}' contains unsupported band channels/modality "
                    "for standard optical RGB VLM inference."
                )

            rgb_image = img.convert("RGB")
        except Exception as exc:
            if "UNSUPPORTED_MODALITY" in str(exc) or "VQA_INVALID_IMAGE" in str(exc):
                raise
            raise ValueError(f"[VQA_INVALID_IMAGE] Failed to open/verify image '{image_path}': {str(exc)}")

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

            return {
                "answer": answer_text,
                "metadata": {
                    "model": self.config.model_name,
                    "model_name": self.config.model_name,
                    "mode": "real",
                    "device": self.config.device,
                    "dtype": self.config.dtype,
                    "is_loaded": True,
                    "confidence_type": "model_reported",
                },
                "confidence": None,
                "evidence": ["Real VLM visual attention & text generation."],
            }
        except Exception as exc:
            raise RuntimeError(f"[VQA_INFERENCE_ERROR] Real VLM inference failed: {str(exc)}")
