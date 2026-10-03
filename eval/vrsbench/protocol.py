"""
SatQuery AI — VRSBench Captioning Protocol and Generation Contract
Defines deterministic generation parameters and prompt conventions.
"""

from typing import Dict, Any

VRSBENCH_CAPTION_PROMPT = "<image>Describe the image in detail"
VRSBENCH_GENERATION_DEFAULTS = {
    "max_new_tokens": 64,
    "do_sample": False,
    "repetition_penalty": 1.0,
    "num_beams": 1,
    "use_cache": True
}


def normalize_caption(caption: str) -> str:
    """
    Standardizes whitespace, strips trailing/leading space and special tokens.
    Preserves casing and punctuation for n-gram metric evaluation.
    """
    if caption is None:
        return ""
    text = str(caption).strip()
    # Normalize multiple whitespaces
    words = text.split()
    return " ".join(words)
