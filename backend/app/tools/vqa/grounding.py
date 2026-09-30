import os
import re
import time
from typing import List, Dict, Any, Tuple
import cv2
import numpy as np
from app.core.logging import logger

# Try loading ultralytics YOLO for object detection
_YOLO_MODEL = None
_YOLO_ATTEMPTED = False


def _get_yolo_model():
    global _YOLO_MODEL, _YOLO_ATTEMPTED
    if not _YOLO_ATTEMPTED:
        _YOLO_ATTEMPTED = True
        try:
            from ultralytics import YOLO
            # Load nano model for light, fast CPU execution
            _YOLO_MODEL = YOLO("yolov8n.pt")
            logger.info("[GROUNDING] Successfully loaded YOLOv8n pretrained detector")
        except Exception as e:
            logger.warning(f"[GROUNDING] Could not load YOLOv8n: {e}")
            _YOLO_MODEL = None
    return _YOLO_MODEL


def classify_spatial_query(query: str) -> Tuple[bool, str]:
    """
    Classify whether a user query requires spatial evidence / bounding box grounding.
    Returns (is_spatial, target_entity).
    """
    q_lower = query.lower().strip()

    spatial_triggers = [
        "where", "locate", "location", "which area", "show", "position",
        "find", "spatial", "bounding box", "coordinates", "pinpoint",
        "detect", "detection", "count", "objects", "buildings", "roads", "vehicles"
    ]

    is_spatial = any(trigger in q_lower for trigger in spatial_triggers)

    # Common remote-sensing target entities
    targets = {
        "water": ["water", "river", "lake", "ocean", "sea", "pond", "stream"],
        "building": ["building", "buildings", "house", "structure", "roof", "construction"],
        "road": ["road", "highway", "street", "path", "lane", "runway"],
        "vegetation": ["vegetation", "forest", "tree", "crop", "agricultural land", "plant", "greenery"],
        "vehicle": ["vehicle", "car", "truck", "vessel", "boat", "ship", "airplane", "bus"],
    }

    target_entity = ""
    for category, keywords in targets.items():
        if any(kw in q_lower for kw in keywords):
            target_entity = category
            break

    # If spatial trigger was found with no specific entity, default to object detection
    if is_spatial and not target_entity:
        target_entity = "object"

    return is_spatial, target_entity


class GroundingEngine:
    """
    Lightweight, real visual grounding engine for satellite & remote-sensing imagery.
    Combines YOLOv8 pretrained object detection with OpenCV spatial/spectral feature analysis.
    Returns bounding box coordinates in original image pixel space.
    """

    @staticmethod
    def detect(image_path: str, target: str = "object") -> Tuple[List[Dict[str, Any]], float, str]:
        """
        Detect target spatial features / objects in the image.
        Returns (boxes, elapsed_ms, model_name).
        boxes format: [
            {
                "label": str,
                "x1": float,
                "y1": float,
                "x2": float,
                "y2": float,
                "confidence": float,
                "image_width": int,
                "image_height": int
            }
        ]
        Coordinates x1, y1, x2, y2 correspond to ORIGINAL uploaded image pixel dimensions.
        """
        start_time = time.perf_counter()
        boxes = []
        model_used = "none"

        if not os.path.exists(image_path):
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return [], elapsed_ms, model_used

        try:
            img = cv2.imread(image_path)
            if img is None:
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                return [], elapsed_ms, model_used

            h, w, _ = img.shape
            if h == 0 or w == 0:
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                return [], elapsed_ms, model_used

            # 1. Run YOLOv8 object detection if available
            yolo_model = _get_yolo_model()
            if yolo_model is not None:
                try:
                    results = yolo_model(image_path, verbose=False, conf=0.25)
                    model_used = "YOLOv8n"
                    for r in results:
                        for b in r.boxes:
                            xyxy = b.xyxy[0].tolist()
                            conf = float(b.conf[0])
                            cls_id = int(b.cls[0])
                            label_name = yolo_model.names.get(cls_id, "object")

                            # Map COCO classes to remote sensing terms if appropriate
                            mapped_label = label_name
                            if label_name in ["car", "truck", "bus", "train"]:
                                mapped_label = "vehicle"
                            elif label_name in ["boat"]:
                                mapped_label = "vessel"
                            elif label_name in ["airplane"]:
                                mapped_label = "aircraft"
                            elif label_name in ["house", "building"]:
                                mapped_label = "building"

                            boxes.append({
                                "label": mapped_label,
                                "x1": round(float(xyxy[0]), 2),
                                "y1": round(float(xyxy[1]), 2),
                                "x2": round(float(xyxy[2]), 2),
                                "y2": round(float(xyxy[3]), 2),
                                "confidence": round(conf, 2),
                                "image_width": w,
                                "image_height": h,
                            })
                except Exception as yolo_err:
                    logger.warning(f"[GROUNDING] YOLO inference error: {yolo_err}")

            # 2. Spectral / Spatial Feature Analysis (OpenCV) for Remote Sensing Targets
            # Run if YOLO produced no boxes or if a specific remote-sensing target (water, building, road) was requested
            if len(boxes) == 0 or target in ["water", "building", "road", "vegetation"]:
                cv_boxes = []

                # Water / River / Lake detection
                if target in ["water", "object"] and len(boxes) == 0:
                    b, g, r = cv2.split(img)
                    mask = (b.astype(int) - r.astype(int) > 15) & (b.astype(int) - g.astype(int) > -20) & (b > 80)
                    mask = mask.astype(np.uint8) * 255
                    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for c in contours:
                        area = cv2.contourArea(c)
                        if area > (h * w * 0.01):  # At least 1% of image area
                            bx, by, bw, bh = cv2.boundingRect(c)
                            conf = min(0.95, round(0.75 + (area / (h * w)), 2))
                            cv_boxes.append({
                                "label": "water",
                                "x1": float(bx),
                                "y1": float(by),
                                "x2": float(bx + bw),
                                "y2": float(by + bh),
                                "confidence": conf,
                                "image_width": w,
                                "image_height": h,
                            })

                # Road / Infrastructure detection
                if target in ["road", "object"] and len(boxes) == 0:
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    edges = cv2.Canny(gray, 50, 150)
                    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for c in contours:
                        area = cv2.contourArea(c)
                        if area > (h * w * 0.005):
                            bx, by, bw, bh = cv2.boundingRect(c)
                            aspect = max(bw, bh) / max(1, min(bw, bh))
                            if aspect > 1.4:
                                cv_boxes.append({
                                    "label": "road",
                                    "x1": float(bx),
                                    "y1": float(by),
                                    "x2": float(bx + bw),
                                    "y2": float(by + bh),
                                    "confidence": 0.85,
                                    "image_width": w,
                                    "image_height": h,
                                })

                # Building / Structure detection
                if target in ["building", "object"] and len(boxes) == 0:
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    blur = cv2.GaussianBlur(gray, (5, 5), 0)
                    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
                    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for c in contours:
                        area = cv2.contourArea(c)
                        if (h * w * 0.005) < area < (h * w * 0.25):
                            bx, by, bw, bh = cv2.boundingRect(c)
                            cv_boxes.append({
                                "label": "building",
                                "x1": float(bx),
                                "y1": float(by),
                                "x2": float(bx + bw),
                                "y2": float(by + bh),
                                "confidence": 0.82,
                                "image_width": w,
                                "image_height": h,
                            })

                if cv_boxes:
                    if model_used == "none":
                        model_used = "OpenCV-FeatureDetector"
                    boxes.extend(cv_boxes)

            # Sort by confidence and limit to top 5 distinct bounding boxes
            boxes = sorted(boxes, key=lambda k: k["confidence"], reverse=True)[:5]

        except Exception as e:
            logger.warning(f"[GROUNDING] Detection exception: {e}")
            boxes = []
            model_used = "failed"

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        return boxes, elapsed_ms, model_used

