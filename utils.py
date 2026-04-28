import cv2
import numpy as np
from collections import deque
from datetime import datetime

# Rolling count history for the chart (last 60 readings)
count_history = deque(maxlen=60)
time_history  = deque(maxlen=60)


def record_count(count):
    count_history.append(count)
    time_history.append(datetime.now().strftime("%H:%M:%S"))


def get_history():
    return list(time_history), list(count_history)


def resize_frame(frame, max_width=960):
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / w
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
    return frame


def frame_to_bytes(frame):
    """Convert OpenCV BGR frame to JPEG bytes for Streamlit display."""
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes()


def bgr_to_rgb(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def compute_zone_density(frame, centroids, grid=(3, 3)):
    """
    Divide the frame into a grid and count people per cell.
    Returns a 2-D numpy array of counts.
    """
    h, w = frame.shape[:2]
    rows, cols = grid
    density = np.zeros((rows, cols), dtype=int)

    cell_h = h / rows
    cell_w = w / cols

    for (cx, cy) in centroids:
        r = min(int(cy / cell_h), rows - 1)
        c = min(int(cx / cell_w), cols - 1)
        density[r, c] += 1

    return density


def draw_zone_grid(frame, density_grid, alpha=0.35):
    """Overlay coloured zone grid on the frame."""
    h, w = frame.shape[:2]
    rows, cols = density_grid.shape
    cell_h = h // rows
    cell_w = w // cols
    overlay = frame.copy()

    max_val = density_grid.max() if density_grid.max() > 0 else 1

    for r in range(rows):
        for c in range(cols):
            val = density_grid[r, c]
            intensity = int(val / max_val * 200)
            # Blue → Green → Red gradient
            color = (0, 200 - intensity, intensity)
            x0, y0 = c * cell_w, r * cell_h
            x1, y1 = x0 + cell_w, y0 + cell_h
            cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
            if val > 0:
                cv2.putText(
                    overlay, str(val),
                    (x0 + cell_w // 2 - 8, y0 + cell_h // 2 + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                )

    return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
