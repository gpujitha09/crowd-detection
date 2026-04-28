import cv2
import numpy as np
import time
from ultralytics import YOLO

# Load model once globally
model = YOLO("yolov8n.pt")  # auto-downloads on first run

DENSITY_LEVELS = [
    (0,  10,  "LOW",      (34, 197, 94),   "🟢"),
    (11, 30,  "MODERATE", (234, 179, 8),   "🟡"),
    (31, 50,  "HIGH",     (249, 115, 22),  "🟠"),
    (51, 999, "DANGER",   (239, 68, 68),   "🔴"),
]

def get_density_level(count):
    for low, high, label, color, icon in DENSITY_LEVELS:
        if low <= count <= high:
            return label, color, icon
    return "DANGER", (239, 68, 68), "🔴"


def detect_people(frame, conf_thresh=0.25):
    """
    Run YOLOv8 inference on a frame.
    Returns annotated frame, count, bounding boxes, centroids, inference_ms.
    """
    start_time = time.perf_counter()
    # Reduced imgsz from 1280 to 640 for much faster real-time processing
    results = model(frame, classes=[0], conf=conf_thresh, imgsz=640, verbose=False)  # class 0 = person
    inference_ms = int((time.perf_counter() - start_time) * 1000)
    
    boxes = results[0].boxes

    centroids = []
    annotated = frame.copy()

    count = len(boxes) if boxes is not None else 0
    label, color, icon = get_density_level(count)
    bgr_color = (color[2], color[1], color[0])  # RGB → BGR for OpenCV

    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), bgr_color, 2)

            # Confidence label
            cv2.putText(
                annotated, f"{conf:.0%}",
                (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, bgr_color, 1, cv2.LINE_AA
            )

            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            centroids.append((cx, cy))

    # Overlay: count banner
    h, w = annotated.shape[:2]
    banner_h = 52
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (10, 10, 20), -1)
    cv2.addWeighted(overlay, 0.75, annotated, 0.25, 0, annotated)

    cv2.putText(
        annotated, f"PEOPLE: {count}  |  {label}",
        (14, 34), cv2.FONT_HERSHEY_DUPLEX,
        0.85, bgr_color, 2, cv2.LINE_AA
    )

    return annotated, count, centroids, label, color, inference_ms
