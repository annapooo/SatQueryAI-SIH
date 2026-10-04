"""
SatQuery AI — VRSBench Text-Guided Grounding Protocol & Contract
Task 7.19 — Text-Guided Grounding

Defines the grounding prompt format, target format, bounding-box parsing,
coordinate validation, and official VRSBench IoU / Accuracy@0.5 calculation.
"""

import re
from typing import List, Optional, Tuple, Dict, Any

# Primary VRSBench grounding prompt template
VRSBENCH_GROUNDING_PROMPT_TEMPLATE = "<image>\n[refer] could you tell me the location for <p>{query}</p>?"

# Generation defaults for grounding
VRSBENCH_GROUNDING_GENERATION_DEFAULTS = {
    "max_new_tokens": 24,
    "do_sample": False,
    "repetition_penalty": 1.0,
    "num_beams": 1,
    "use_cache": True
}


def build_grounding_prompt(query: str) -> str:
    """Constructs the canonical VRSBench referring prompt."""
    query_clean = str(query).strip()
    return VRSBENCH_GROUNDING_PROMPT_TEMPLATE.format(query=query_clean)


def parse_grounding_box(pred_text: str) -> Optional[List[int]]:
    """
    Parses a bounding box from model output.
    Supports:
      1. Standard VRSBench format: '{<25><40><33><60>}' -> [25, 40, 33, 60]
      2. PaliGemma location tokens: '<loc0250><loc0400><loc0330><loc0600>' -> [25, 40, 33, 60]
      3. Plain integer lists: '25 40 33 60' or '[25, 40, 33, 60]' -> [25, 40, 33, 60]
    
    Returns:
      List of 4 integers [c0, c1, c2, c3] normalized to 0-100 scale, or None if unparseable.
    """
    if not pred_text or not isinstance(pred_text, str):
        return None

    # Check for loc tokens first: e.g. <loc0250>
    loc_matches = re.findall(r"<loc(\d{4})>", pred_text)
    if len(loc_matches) >= 4:
        # loc tokens are 0-1024 (or 0-1000). Convert to 0-100 integer bins.
        c0 = int(round(int(loc_matches[0]) * 100.0 / 1024.0))
        c1 = int(round(int(loc_matches[1]) * 100.0 / 1024.0))
        c2 = int(round(int(loc_matches[2]) * 100.0 / 1024.0))
        c3 = int(round(int(loc_matches[3]) * 100.0 / 1024.0))
        box = [c0, c1, c2, c3]
        return validate_and_order_box(box)

    # General digit extraction: matching VRSBench official evaluation script
    digits = [int(n) for n in re.findall(r"\d+", pred_text)]
    if len(digits) >= 4:
        box = digits[:4]
        return validate_and_order_box(box)

    return None


def validate_and_order_box(box: List[int]) -> Optional[List[int]]:
    """
    Validates that box has 4 coordinates within reasonable bounds [0, 150].
    Orders coordinates such that c0 <= c2 and c1 <= c3.
    """
    if len(box) != 4:
        return None
    c0, c1, c2, c3 = box
    # Ensure coordinates are within valid range (allowing minor margin for boundary boxes)
    if any(c < 0 or c > 150 for c in [c0, c1, c2, c3]):
        return None
    # Ensure min <= max
    min0, max0 = min(c0, c2), max(c0, c2)
    min1, max1 = min(c1, c3), max(c1, c3)
    return [min0, min1, max0, max1]


def format_grounding_box(box: List[int]) -> str:
    """Formats 4 integer coordinates into VRSBench format '{<c0><c1><c2><c3>}'."""
    assert len(box) == 4
    return "{" + f"<{box[0]}><{box[1]}><{box[2]}><{box[3]}>" + "}"


def compute_iou(bbox1: List[int], bbox2: List[int]) -> float:
    """
    Official VRSBench Intersection-over-Union (IoU) calculation.
    Exact implementation from VRSBench official eval_utils.py / compute_metrics.ipynb.
    
    Formula uses discrete (+1) coordinate convention:
      intersection_area = max(0, x_inter2 - x_inter1 + 1) * max(0, y_inter2 - y_inter1 + 1)
      area1 = (x2 - x1 + 1) * (y2 - y1 + 1)
      area2 = (x4 - x3 + 1) * (y4 - y3 + 1)
      union_area = area1 + area2 - intersection_area
      IoU = intersection_area / union_area
    """
    if not bbox1 or not bbox2 or len(bbox1) != 4 or len(bbox2) != 4:
        return 0.0

    x1, y1, x2, y2 = bbox1
    x3, y3, x4, y4 = bbox2

    intersection_x1 = max(x1, x3)
    intersection_y1 = max(y1, y3)
    intersection_x2 = min(x2, x4)
    intersection_y2 = min(y2, y4)

    intersection_w = max(0, intersection_x2 - intersection_x1 + 1)
    intersection_h = max(0, intersection_y2 - intersection_y1 + 1)
    intersection_area = intersection_w * intersection_h

    bbox1_area = (x2 - x1 + 1) * (y2 - y1 + 1)
    bbox2_area = (x4 - x3 + 1) * (y4 - y3 + 1)
    union_area = bbox1_area + bbox2_area - intersection_area

    if union_area <= 0:
        return 0.0

    return float(intersection_area / union_area)


def compute_grounding_metrics(
    predictions: List[Dict[str, Any]],
    thresholds: List[float] = [0.5, 0.7]
) -> Dict[str, Any]:
    """
    Computes official VRSBench grounding evaluation metrics:
      - Mean IoU
      - Median IoU
      - Accuracy@0.5 (primary benchmark metric)
      - Accuracy@0.7
      - Valid prediction rate
      - Malformed prediction rate
      - Cumulative IoU
    """
    total = len(predictions)
    if total == 0:
        return {
            "total_samples": 0,
            "valid_samples": 0,
            "mean_iou": 0.0,
            "median_iou": 0.0,
            "accuracy_at_0_5": 0.0,
            "accuracy_at_0_7": 0.0,
            "valid_rate": 0.0,
            "malformed_rate": 0.0,
            "cumulative_iou": 0.0
        }

    ious = []
    valid_count = 0
    cum_intersection = 0
    cum_union = 0
    acc_counts = {th: 0 for th in thresholds}

    for pred in predictions:
        gt_box = pred.get("ground_truth_box")
        pred_box = pred.get("predicted_box")

        if pred_box is not None and gt_box is not None:
            valid_count += 1
            iou = compute_iou(pred_box, gt_box)
            ious.append(iou)

            for th in thresholds:
                if iou >= th:
                    acc_counts[th] += 1

            # Cumulative intersection and union
            x1, y1, x2, y2 = pred_box
            x3, y3, x4, y4 = gt_box
            inter_w = max(0, min(x2, x4) - max(x1, x3) + 1)
            inter_h = max(0, min(y2, y4) - max(y1, y3) + 1)
            inter = inter_w * inter_h
            a1 = (x2 - x1 + 1) * (y2 - y1 + 1)
            a2 = (x4 - x3 + 1) * (y4 - y3 + 1)
            union = a1 + a2 - inter
            cum_intersection += inter
            cum_union += union
        else:
            ious.append(0.0)

    import numpy as np
    mean_iou = float(np.mean(ious)) if ious else 0.0
    median_iou = float(np.median(ious)) if ious else 0.0
    cum_iou = float(cum_intersection / cum_union) if cum_union > 0 else 0.0

    return {
        "total_samples": total,
        "valid_samples": valid_count,
        "valid_prediction_rate": round(valid_count / total, 4),
        "malformed_prediction_rate": round((total - valid_count) / total, 4),
        "mean_iou": round(mean_iou, 4),
        "median_iou": round(median_iou, 4),
        "accuracy_at_0_5": round(acc_counts.get(0.5, 0) / total, 4),
        "accuracy_at_0_7": round(acc_counts.get(0.7, 0) / total, 4),
        "cumulative_iou": round(cum_iou, 4)
    }
