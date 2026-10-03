"""
SatQuery AI — RSVQA Benchmark Evaluator Module
"""

from eval.rsvqa.evaluator import RSVQAOfficialEvaluator
from eval.rsvqa.metrics import normalize_rsvqa_answer
from eval.rsvqa.protocol import RSVQA_PROMPT_TEMPLATE, RSVQA_GENERATION_DEFAULTS

__all__ = [
    "RSVQAOfficialEvaluator",
    "normalize_rsvqa_answer",
    "RSVQA_PROMPT_TEMPLATE",
    "RSVQA_GENERATION_DEFAULTS",
]
