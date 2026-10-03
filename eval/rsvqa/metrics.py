"""
SatQuery AI — RSVQA Answer Normalization & Metrics
Canonical answer matching adhering to Task 7.16B and established repo conventions.
"""


def normalize_rsvqa_answer(pred: str) -> str:
    """
    Normalize prediction to match RSVQA ground-truth convention.
    - lowercase
    - strip leading/trailing whitespace
    - strip trailing punctuation (. , ; ! ? :)
    """
    if pred is None:
        return ""
    p = str(pred).strip().lower()
    p = p.rstrip(".,;!?:")
    p = p.strip()
    return p
