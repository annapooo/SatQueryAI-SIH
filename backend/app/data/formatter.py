"""
SatQuery AI - PaliGemma 2 Formatter for Remote Sensing VQA
"""

from typing import Dict, Any
from .schema import VQASample


def format_paligemma_example(sample: VQASample, prefix_image_token: bool = True) -> Dict[str, Any]:
    """
    Formats a normalized VQASample into the canonical PaliGemma 2 prompt and target pair.
    
    Standard PaliGemma 2 VQA format:
    Prompt: "<image>\nanswer en {question}" (or "answer en {question}\n" when processor adds image tokens)
    Target: "{normalized_answer}"
    """
    clean_question = sample.question.strip()
    clean_answer = sample.normalized_answer.strip()

    if prefix_image_token:
        prompt = f"<image>\nanswer en {clean_question}"
    else:
        prompt = f"answer en {clean_question}\n"

    return {
        "sample_id": sample.sample_id,
        "image_path": sample.image_path,
        "prompt": prompt,
        "target": clean_answer,
        "question": clean_question,
        "ground_truth": clean_answer,
        "dataset": sample.dataset,
        "split": sample.split,
        "question_type": sample.question_type,
    }
