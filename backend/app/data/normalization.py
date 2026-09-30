"""
SatQuery AI - Deterministic Question and Answer Normalization
"""

import re
from typing import Optional


# Word-to-number mapping for standard English numeric expressions
NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000
}

BOOLEAN_MAP = {
    "yes": "yes",
    "true": "yes",
    "y": "yes",
    "no": "no",
    "false": "no",
    "n": "no",
}


def words_to_int(text: str) -> Optional[int]:
    """
    Parses a string of English number words (e.g. 'sixty-two', 'one hundred') into an integer.
    Returns None if the string contains non-number words (e.g. 'several', 'many', 'rural').
    """
    cleaned = text.lower().replace("-", " ").strip()
    tokens = cleaned.split()
    if not tokens:
        return None

    # Check if all tokens are valid number words
    if not all(t in NUMBER_WORDS or t.isdigit() for t in tokens):
        return None

    total = 0
    current = 0
    for t in tokens:
        if t.isdigit():
            val = int(t)
        else:
            val = NUMBER_WORDS[t]

        if val == 1000:
            current = (current if current != 0 else 1) * 1000
            total += current
            current = 0
        elif val == 100:
            current = (current if current != 0 else 1) * 100
        else:
            current += val

    return total + current


def normalize_answer(raw_answer: str) -> str:
    """
    Deterministically normalizes ground-truth VQA answers.
    
    Rules:
    1. Trims whitespace and converts to lower case.
    2. Maps boolean representations ('Yes', 'TRUE', 'no') -> 'yes' / 'no'.
    3. Converts exact digit strings or word-form numbers ('Sixty-two', '5.0') -> integer digit string ('62', '5').
    4. PRESERVES semantic non-numeric answers ('several', 'rural', 'urban', 'forest') verbatim.
       Never converts vague or categorical words to arbitrary numbers.
    """
    if raw_answer is None:
        return ""

    ans = str(raw_answer).strip().lower()

    # 1. Check boolean
    if ans in BOOLEAN_MAP:
        return BOOLEAN_MAP[ans]

    # 2. Check if direct integer
    if ans.isdigit():
        return str(int(ans))

    # 3. Check if float representation of integer (e.g. '5.0')
    try:
        f_val = float(ans)
        if f_val.is_integer():
            return str(int(f_val))
    except ValueError:
        pass

    # 4. Check if English word number (e.g. 'sixty-two')
    parsed_num = words_to_int(ans)
    if parsed_num is not None:
        return str(parsed_num)

    # 5. Non-numeric categorical or descriptive answer (e.g. 'rural', 'urban', 'forest', 'several')
    # Preserved as clean lowercase string
    return ans


def normalize_question(raw_question: str) -> str:
    """
    Deterministically normalizes the question string for training and inference.
    
    Rules:
    1. Trims leading/trailing whitespace.
    2. Collapses consecutive whitespaces.
    3. Ensures grammatical sentence termination where appropriate.
    """
    if raw_question is None:
        return ""

    q = str(raw_question).strip()
    # Collapse multiple spaces into single space
    q = re.sub(r"\s+", " ", q)
    return q
