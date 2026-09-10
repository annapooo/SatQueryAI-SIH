import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class VQAConfig:
    """Configuration options for Remote-Sensing VQA models and adapters."""

    mock_mode: bool = False
    vqa_backend: str = "smolvlm"  # "smolvlm" | "paligemma"
    model_name: str = "HuggingFaceTB/SmolVLM-256M-Instruct"
    processor_name: Optional[str] = None
    device: str = "cpu"
    dtype: str = "float32"
    max_new_tokens: int = 128
    prompt_template: str = (
        "You are a remote-sensing visual question answering assistant. "
        "Analyze the satellite image carefully and answer the user's question "
        "using only visual evidence from the image.\n\n"
        "Question: {question}\n\n"
        "Answer concisely."
    )

    @classmethod
    def from_env(cls) -> "VQAConfig":
        """Build VQAConfig from environment variables with sensible defaults."""
        mock_env = os.getenv("MOCK_MODE", "false").lower() in ("true", "1", "yes")
        vqa_backend = os.getenv("VQA_BACKEND", "smolvlm").lower()

        if vqa_backend == "paligemma":
            default_model = "google/paligemma-3b-ft-rsvqa-lr-448"
        else:
            default_model = os.getenv("SMOLVLM_MODEL_NAME", "HuggingFaceTB/SmolVLM-256M-Instruct")

        model_name = os.getenv("VQA_MODEL_NAME", default_model)
        processor_name = os.getenv("VQA_PROCESSOR_NAME", None)
        device = os.getenv("VQA_DEVICE", "cpu")
        dtype = os.getenv("VQA_DTYPE", "float32" if device == "cpu" else "bfloat16")
        return cls(
            mock_mode=mock_env,
            vqa_backend=vqa_backend,
            model_name=model_name,
            processor_name=processor_name,
            device=device,
            dtype=dtype,
        )
