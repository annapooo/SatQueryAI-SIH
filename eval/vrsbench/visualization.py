"""
SatQuery AI — VRSBench Visual Grounding Validation & Visualization Utility
Task 7.19 — Text-Guided Grounding

Renders debug visualizations overlaying:
- Original satellite image
- Query phrase
- Ground-truth bounding box (Green)
- Predicted bounding box (Red)
- Computed IoU and Accuracy@0.5 status
"""

import os
import json
from typing import List, Optional, Dict, Any
from PIL import Image, ImageDraw, ImageFont


def draw_grounding_sample(
    image_path: str,
    query: str,
    gt_box: List[int],
    pred_box: Optional[List[int]],
    iou: float,
    output_path: str
):
    """
    Renders an image with overlaid ground-truth (green) and predicted (red) bounding boxes.
    Coordinates in gt_box and pred_box are in [0, 100] normalized scale: [xmin, ymin, xmax, ymax].
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    draw = ImageDraw.Draw(image)

    # 1. Convert normalized [0, 100] to image pixels
    def to_pixel_box(box_100: List[int]):
        x1 = int(round(box_100[0] * width / 100.0))
        y1 = int(round(box_100[1] * height / 100.0))
        x2 = int(round(box_100[2] * width / 100.0))
        y2 = int(round(box_100[3] * height / 100.0))
        # Ensure x1 <= x2, y1 <= y2
        return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]

    # Draw Ground Truth (Green)
    if gt_box and len(gt_box) == 4:
        px_gt = to_pixel_box(gt_box)
        draw.rectangle(px_gt, outline="#00FF00", width=3)
        draw.text((px_gt[0] + 4, max(0, px_gt[1] - 14)), "GT", fill="#00FF00")

    # Draw Prediction (Red or Cyan)
    if pred_box and len(pred_box) == 4:
        px_pred = to_pixel_box(pred_box)
        draw.rectangle(px_pred, outline="#FF3333", width=3)
        draw.text((px_pred[0] + 4, min(height - 14, px_pred[3] + 2)), f"Pred (IoU={iou:.2f})", fill="#FF3333")

    # Draw banner at top with Query and IoU
    banner_h = 36
    banner = Image.new("RGB", (width, banner_h), color="#1E1E1E")
    banner_draw = ImageDraw.Draw(banner)
    text = f"Query: {query[:60]}... | IoU: {iou:.3f} [{'PASS' if iou >= 0.5 else 'FAIL'}]"
    banner_draw.text((10, 10), text, fill="#FFFFFF")

    # Composite banner and image
    combined = Image.new("RGB", (width, height + banner_h))
    combined.paste(banner, (0, 0))
    combined.paste(image, (0, banner_h))

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    combined.save(output_path)


def render_visualizations_from_predictions(
    predictions_path: str,
    output_dir: str = "results/grounding_visualizations",
    max_samples: int = 10
):
    """Renders debug visualizations for the first N samples in a predictions JSONL."""
    if not os.path.exists(predictions_path):
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

    os.makedirs(output_dir, exist_ok=True)
    count = 0

    with open(predictions_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line.strip())
            sample_id = item["sample_id"]
            img_path = item["image_path"]
            query = item["query"]
            gt_box = item["ground_truth_box"]
            pred_box = item.get("predicted_box")
            iou = item.get("iou", 0.0)

            out_fn = os.path.join(output_dir, f"{sample_id}_vis.png")
            draw_grounding_sample(
                image_path=img_path,
                query=query,
                gt_box=gt_box,
                pred_box=pred_box,
                iou=iou,
                output_path=out_fn
            )
            count += 1
            if count >= max_samples:
                break

    print(f"[Visualization] Rendered {count} debug grounding images to {output_dir}")
