import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class VQAConfig:
    """Configuration options for Remote-Sensing VQA models and adapters."""

    mock_mode: bool = True
    model_name: str = "google/paligemma-3b-ft-rsvqa-lr-448"
    processor_name: Optional[str] = None
    device: str = "cpu"
    dtype: str = "float32"
    max_new_tokens: int = 128
    prompt_template: str = (
        "You are a remote-sensing visual question answering system. "
        "Analyze the provided Earth-observation image.\n\n"
        "Question: {question}\n\n"
        "Answer using only information supported by the image. "
        "If the requested information cannot be determined reliably, say so. "
        "Give a concise answer."
    )

    @classmethod
    def from_env(cls) -> "VQAConfig":
        """Build VQAConfig from environment variables with sensible defaults."""
        mock_env = os.getenv("MOCK_MODE", "true").lower() in ("true", "1", "yes")
        model_name = os.getenv("VQA_MODEL_NAME", "google/paligemma-3b-ft-rsvqa-lr-448")
        processor_name = os.getenv("VQA_PROCESSOR_NAME", None)
        device = os.getenv("VQA_DEVICE", "cpu")
        dtype = os.getenv("VQA_DTYPE", "float32")
        return cls(
            mock_mode=mock_env,
            model_name=model_name,
            processor_name=processor_name,
            device=device,
            dtype=dtype,
        )
