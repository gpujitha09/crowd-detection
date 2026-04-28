import cv2
import numpy as np


def generate_heatmap(frame, centroids, radius=60, alpha=0.55):
    """
    Overlay a Gaussian density heatmap on the frame.

    Args:
        frame      : BGR frame from OpenCV
        centroids  : list of (cx, cy) tuples from detector
        radius     : spread of each person's heat blob
        alpha      : transparency of heatmap overlay (0–1)

    Returns:
        heatmap_frame : frame with colored heatmap blended in
        raw_heat      : raw float32 density map (for analytics)
    """
    h, w = frame.shape[:2]
    heat = np.zeros((h, w), dtype=np.float32)

    for (cx, cy) in centroids:
        # Create a Gaussian blob centred at each person
        x0 = max(0, cx - radius)
        x1 = min(w, cx + radius)
        y0 = max(0, cy - radius)
        y1 = min(h, cy + radius)

        for y in range(y0, y1):
            for x in range(x0, x1):
                dist2 = (x - cx) ** 2 + (y - cy) ** 2
                heat[y, x] += np.exp(-dist2 / (2 * (radius / 2) ** 2))

    # Vectorised version (faster, replaces the inner loops above)
    heat = np.zeros((h, w), dtype=np.float32)
    if centroids:
        yy, xx = np.mgrid[0:h, 0:w]
        for (cx, cy) in centroids:
            sigma = radius / 2
            blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
            heat += blob

    # Normalise to 0-255
    if heat.max() > 0:
        heat_norm = (heat / heat.max() * 255).astype(np.uint8)
    else:
        heat_norm = heat.astype(np.uint8)

    # Apply colour map (COLORMAP_JET: blue=sparse, red=dense)
    colored = cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET)

    # Blend with original frame
    blended = cv2.addWeighted(frame, 1 - alpha, colored, alpha, 0)

    # Add legend
    blended = _draw_legend(blended)

    return blended, heat


def _draw_legend(frame):
    h, w = frame.shape[:2]
    lw, lh = 160, 22
    x0, y0 = w - lw - 12, h - lh - 12

    gradient = np.zeros((lh, lw, 3), dtype=np.uint8)
    for i in range(lw):
        val = int(i / lw * 255)
        color = cv2.applyColorMap(np.array([[val]], dtype=np.uint8), cv2.COLORMAP_JET)[0, 0]
        gradient[:, i] = color

    frame[y0:y0 + lh, x0:x0 + lw] = gradient
    cv2.rectangle(frame, (x0, y0), (x0 + lw, y0 + lh), (255, 255, 255), 1)
    cv2.putText(frame, "Sparse", (x0, y0 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 220, 255), 1)
    cv2.putText(frame, "Dense", (x0 + lw - 38, y0 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 180, 255), 1)

    return frame
