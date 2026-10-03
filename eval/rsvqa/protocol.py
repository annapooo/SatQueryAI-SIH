"""
SatQuery AI — RSVQA Prompt Contract and Generation Protocol
Adheres strictly to Task 7.16B:
Prompt: <image>answer en {question}
Target: {answer}
Decoding: do_sample=False, repetition_penalty=1.0, max_new_tokens=16
"""

RSVQA_PROMPT_TEMPLATE = "<image>answer en {question}"
RSVQA_TARGET_TEMPLATE = "{answer}"

RSVQA_GENERATION_DEFAULTS = {
    "max_new_tokens": 16,
    "do_sample": False,
    "repetition_penalty": 1.0,
    "num_beams": 1,
}
