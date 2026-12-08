"""YOLOv8 ambulance detection helpers."""

from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO


DEFAULT_WEIGHTS = "best.pt"


def resolve_weights_path(configured_path: str) -> str | None:
    """Return the first existing weights path from the user path or local defaults."""
    candidates = [
        configured_path,
        DEFAULT_WEIGHTS,
        os.path.join(os.path.dirname(__file__), "best.pt"),
        os.path.join(os.path.dirname(__file__), "weights", "best.pt"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


@st.cache_resource
def load_model(path: str) -> YOLO:
    """Load and cache the YOLOv8 weights."""
    return YOLO(path)


def detect_ambulances(
    model: YOLO,
    frame_bgr: np.ndarray,
    conf: float,
) -> tuple[np.ndarray, int, float, list[dict[str, Any]]]:
    """Run YOLO on a BGR frame.

    Returns:
        annotated_bgr: Frame with bounding boxes drawn.
        count: Number of detected objects.
        max_conf: Highest detection confidence in the frame (0.0 if none).
        detections: List of detection metadata dicts (label, conf, bbox).
    """
    result = model.predict(frame_bgr, conf=conf, verbose=False)[0]
    annotated = result.plot()
    boxes = result.boxes
    count = len(boxes)
    max_conf = float(boxes.conf.max()) if count else 0.0

    detections: list[dict[str, Any]] = []
    names = getattr(result, "names", {}) or {}
    for i in range(count):
        cls_id = int(boxes.cls[i]) if boxes.cls is not None else 0
        conf_val = float(boxes.conf[i])
        xyxy = [round(float(v), 1) for v in boxes.xyxy[i].tolist()]
        detections.append({
            "label": names.get(cls_id, f"class_{cls_id}"),
            "conf": conf_val,
            "bbox": xyxy,
        })

    return annotated, count, max_conf, detections


def make_thumbnail(frame_bgr: np.ndarray, width: int = 400) -> np.ndarray:
    """Convert a BGR frame to an RGB thumbnail resized to the target width."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if w == 0:
        return rgb
    new_h = max(1, int(width * h / w))
    return cv2.resize(rgb, (width, new_h))
