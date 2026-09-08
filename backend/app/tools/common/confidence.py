from typing import List


def calculate_confidence(scores: List[float], default: float = 0.85) -> float:
    """Calculate aggregate confidence score clamped between 0.0 and 1.0."""
    if not scores:
        return default
    avg_score = sum(scores) / len(scores)
    return round(max(0.0, min(1.0, float(avg_score))), 2)
