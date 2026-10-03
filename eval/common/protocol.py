"""
SatQuery AI — Evaluation Protocol & Environment Metadata Capture
"""

import sys
import platform
import datetime
from typing import Dict, Any
import torch


def capture_runtime_environment() -> Dict[str, Any]:
    """Capture full hardware, OS, and framework environment metadata."""
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU"
    device_capability = torch.cuda.get_device_capability(0) if cuda_available else None
    device_memory_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1) if cuda_available else 0.0

    # Libraries
    import transformers
    import peft
    import PIL

    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "os_platform": platform.platform(),
        "os_system": platform.system(),
        "processor_architecture": platform.machine(),
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda if cuda_available else None,
        "device_name": device_name,
        "device_capability": device_capability,
        "device_memory_mb": device_memory_mb,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "peft_version": peft.__version__,
        "pillow_version": PIL.__version__,
    }


class EvaluationProtocol:
    """Standardized protocol container for benchmark evaluations."""

    def __init__(
        self,
        benchmark: str,
        split: str,
        checkpoint_name: str,
        checkpoint_dir: str,
        base_model_id: str,
        prompt_template: str,
        max_new_tokens: int = 16,
        do_sample: bool = False,
        repetition_penalty: float = 1.0,
        quantization: str = "4bit-nf4",
        compute_dtype: str = "float16",
        manifest_path: str = "",
        manifest_sha256: str = "",
        sample_count: int = 0,
        unique_image_count: int = 0
    ):
        self.benchmark = benchmark
        self.split = split
        self.checkpoint_name = checkpoint_name
        self.checkpoint_dir = checkpoint_dir
        self.base_model_id = base_model_id
        self.prompt_template = prompt_template
        self.generation_parameters = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": repetition_penalty,
            "num_beams": 1,
            "use_cache": True
        }
        self.quantization = quantization
        self.compute_dtype = compute_dtype
        self.manifest_path = manifest_path
        self.manifest_sha256 = manifest_sha256
        self.sample_count = sample_count
        self.unique_image_count = unique_image_count
        self.runtime_environment = capture_runtime_environment()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "split": self.split,
            "checkpoint_name": self.checkpoint_name,
            "checkpoint_dir": self.checkpoint_dir,
            "base_model_id": self.base_model_id,
            "prompt_template": self.prompt_template,
            "generation_parameters": self.generation_parameters,
            "quantization": self.quantization,
            "compute_dtype": self.compute_dtype,
            "manifest_path": self.manifest_path,
            "manifest_sha256": self.manifest_sha256,
            "sample_count": self.sample_count,
            "unique_image_count": self.unique_image_count,
            "runtime_environment": self.runtime_environment
        }
