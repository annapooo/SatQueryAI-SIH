"""
SatQuery AI - Rule-based Question Type Taxonomy for Remote Sensing VQA
"""

import re

QUESTION_TYPE_SOURCE = "rule_based"

# Patterns for each taxonomy class
COMPARISON_PATTERNS = [
    r"\bmore than\b",
    r"\bless than\b",
    r"\bfewer than\b",
    r"\bgreater than\b",
    r"\bequal to\b",
    r"\bare there more\b",
    r"\bare there less\b",
    r"\bhigher than\b",
    r"\blower than\b",
    r"\bcompared to\b",
    r"\bis the number of .* equal to\b",
]

COUNTING_PATTERNS = [
    r"\bhow many\b",
    r"\bwhat is the number of\b",
    r"\bwhat is the amount of\b",
    r"\bnumber of\b",
    r"\bamount of\b",
    r"\bcount of\b",
]

CLASSIFICATION_PATTERNS = [
    r"\brural or an urban\b",
    r"\brural or urban\b",
    r"\burban or rural\b",
    r"\bwhat type of\b",
    r"\bwhat kind of\b",
    r"\bwhich class\b",
    r"\bwhich category\b",
    r"\bclassify\b",
]

SPATIAL_PATTERNS = [
    r"\bcircular\b",
    r"\bto the north\b",
    r"\bto the south\b",
    r"\bto the east\b",
    r"\bto the west\b",
    r"\badjacent to\b",
    r"\bbetween\b",
    r"\bsurrounded by\b",
    r"\bwhere is\b",
    r"\bwhere are\b",
    r"\blocation of\b",
    r"\bnext to\b",
    r"\bnear\b",
]

PRESENCE_PATTERNS = [
    r"\bis there\b",
    r"\bare there\b",
    r"\bis a\b",
    r"\bis an\b",
    r"\bpresence of\b",
    r"\bpresent\b",
    r"\bexist\b",
]


def classify_question_type(question: str) -> str:
    """
    Classifies a remote-sensing question into a standardized taxonomy class.
    
    Precedence order:
    1. Comparison (e.g. 'Are there more X than Y?' takes precedence over 'Are there')
    2. Counting (e.g. 'How many X are there?')
    3. Classification (e.g. 'Is it a rural or an urban area?')
    4. Spatial (e.g. 'Is there a circular water area?')
    5. Presence (e.g. 'Is there a forest?')
    6. Other (fallback)
    """
    if not question:
        return "other"

    q_lower = question.lower().strip()

    # 1. Comparison
    for pattern in COMPARISON_PATTERNS:
        if re.search(pattern, q_lower):
            return "comparison"

    # 2. Counting
    for pattern in COUNTING_PATTERNS:
        if re.search(pattern, q_lower):
            return "counting"

    # 3. Classification
    for pattern in CLASSIFICATION_PATTERNS:
        if re.search(pattern, q_lower):
            return "classification"

    # 4. Spatial
    for pattern in SPATIAL_PATTERNS:
        if re.search(pattern, q_lower):
            return "spatial"

    # 5. Presence
    for pattern in PRESENCE_PATTERNS:
        if re.search(pattern, q_lower):
            return "presence"

    return "other"
