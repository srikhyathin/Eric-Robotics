"""Shared inference and visualization helpers."""
from __future__ import annotations

import cv2
from ultralytics import YOLO

from .distance import CameraGeometry, format_distance


def load_detector(weights: str) -> YOLO:
    return YOLO(weights)


def predict_and_annotate(model: YOLO, frame, camera: CameraGeometry, **predict_kwargs):
    results = model.predict(frame, verbose=False, **predict_kwargs)
    result = results[0]
    annotated = frame.copy()
    if result.boxes is None:
        return annotated, result
    names = result.names
    for box in result.boxes:
        cls_id = int(box.cls.item())
        name = str(names[cls_id]).lower().replace(" ", "_")
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        distance = camera.distance_m(name, max(0, y2 - y1))
        label_name = {"stop_sign": "Stop Sign", "cone": "Cone", "barrier": "Barrier"}.get(name, name.replace("_", " ").title())
        label = f"{label_name}, {format_distance(distance)}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 220, 40), 2)
        cv2.putText(annotated, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 220, 40), 2, cv2.LINE_AA)
    return annotated, result
