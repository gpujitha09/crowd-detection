import cv2
import time
import tempfile
import os
import numpy as np
import streamlit as st
import pandas as pd
from detector import detect_people, get_density_level
from heatmap import generate_heatmap
from alerts import evaluate_alert, get_alert_log, reset_log, THRESHOLDS, ICONS
from utils import (
    resize_frame, frame_to_bytes, bgr_to_rgb,
    compute_zone_density, draw_zone_grid,
    record_count, get_history
)

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Crowd Density Detection",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CUSTOM CSS  — Dark industrial theme
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    background: #080c10;
    color: #c9d6e3;
    font-family: 'Rajdhani', sans-serif;
}
[data-testid="stSidebar"] {
    background: #0d1117 !important;
    border-right: 1px solid #1e2a38;
}
h1, h2, h3 { font-family: 'Rajdhani', sans-serif; letter-spacing: 2px; }
.metric-card {
    background: #0d1117;
    border: 1px solid #1e2a38;
    border-radius: 8px;
    padding: 18px 22px;
    text-align: center;
    margin-bottom: 10px;
}
.metric-value { font-family: 'Share Tech Mono', monospace; font-size: 2.6rem; font-weight: 700; }
.metric-label { font-size: 0.78rem; letter-spacing: 3px; text-transform: uppercase; color: #607b96; margin-top: 4px; }
.alert-card {
    background: #0d1117;
    border-left: 4px solid;
    border-radius: 6px;
    padding: 10px 14px;
    margin-bottom: 8px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.82rem;
}
.badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}
stButton > button {
    background: #1e2a38;
    color: #c9d6e3;
    border: 1px solid #2e3f52;
    border-radius: 6px;
    font-family: 'Rajdhani', sans-serif;
    letter-spacing: 1px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# SIDEBAR — Controls
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ CONTROLS")
    st.markdown("---")

    source = st.radio("📡 Input Source", ["📷 Webcam", "🎥 Upload Video"], index=0)
    st.markdown("---")

    st.markdown("### 🖼️ View Mode")
    view_mode = st.selectbox(
        "Display",
        ["Detection Boxes", "Heatmap Overlay", "Zone Grid", "All Layers"],
    )
    st.markdown("---")

    st.markdown("### 🚨 Alert Thresholds")
    danger_thresh = st.slider("Danger above (people)", 10, 200, 50)
    high_thresh   = st.slider("High above (people)",   5,  100, 30)
    moderate_thresh = st.slider("Moderate above (people)", 1, 50, 10)
    st.markdown("---")

    conf_thresh = st.slider("Detection Confidence", 0.1, 1.0, 0.4, 0.05)
    frame_skip  = st.slider("Process every N frames", 1, 5, 1)
    st.markdown("---")

    if st.button("🗑️ Clear Alert Log"):
        reset_log()

    st.markdown("---")
    st.markdown(
        "<div style='color:#3d5068;font-size:0.72rem;letter-spacing:1px;'>"
        "REAL-TIME CROWD DETECTION<br>YOLOv8 · OpenCV · Streamlit"
        "</div>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='letter-spacing:4px;color:#7eb8f7;margin-bottom:0;'>👥 CROWD DENSITY DETECTION</h1>"
    "<p style='color:#3d5068;letter-spacing:3px;font-size:0.8rem;margin-top:2px;'>REAL-TIME DEEP LEARNING · YOLOv8</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ─────────────────────────────────────────────────────────────
# LAYOUT — Two columns: Video | Metrics + Alerts
# ─────────────────────────────────────────────────────────────
col_video, col_panel = st.columns([2.4, 1])

with col_video:
    video_placeholder = st.empty()
    status_placeholder = st.empty()

with col_panel:
    st.markdown("### 📊 LIVE METRICS")
    m1, m2 = st.columns(2)
    count_placeholder  = m1.empty()
    level_placeholder  = m2.empty()
    peak_placeholder   = st.empty()
    avg_placeholder    = st.empty()

    st.markdown("---")
    st.markdown("### 🚨 ALERT LOG")
    alert_placeholder = st.empty()

st.markdown("---")
st.markdown("### 📈 COUNT HISTORY")
chart_placeholder = st.empty()

# ─────────────────────────────────────────────────────────────
# HELPER: render metric card
# ─────────────────────────────────────────────────────────────
def metric_card(label, value, color="#7eb8f7"):
    return f"""
    <div class="metric-card">
        <div class="metric-value" style="color:{color};">{value}</div>
        <div class="metric-label">{label}</div>
    </div>"""


def render_alert_log():
    logs = get_alert_log()
    if not logs:
        return "<div style='color:#3d5068;font-size:0.8rem;'>No alerts yet.</div>"
    html = ""
    for a in logs[:8]:
        html += (
            f"<div class='alert-card' style='border-color:{a[\"color\"]};'>"
            f"<span style='color:{a[\"color\"]};'>{a['icon']} {a['level']}</span>"
            f"<span style='color:#3d5068;'> · {a['timestamp']}</span><br>"
            f"<span style='color:#8aa5bf;'>{a['message']}</span>"
            f"</div>"
        )
    return html


# ─────────────────────────────────────────────────────────────
# MAIN PROCESSING LOOP
# ─────────────────────────────────────────────────────────────
def process_stream(cap, is_video_file=False):
    frame_idx  = 0
    peak_count = 0
    running_sum = 0
    running_n   = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            if is_video_file:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop video
                continue
            break

        frame_idx += 1
        if frame_idx % frame_skip != 0:
            continue

        frame = resize_frame(frame)

        # ── Detection ──────────────────────────────────────────
        annotated, count, centroids, level, rgb_color = detect_people(frame)
        hex_color = "#{:02x}{:02x}{:02x}".format(*rgb_color)

        # ── View modes ─────────────────────────────────────────
        if view_mode == "Heatmap Overlay":
            display, _ = generate_heatmap(annotated, centroids)
        elif view_mode == "Zone Grid":
            density_grid = compute_zone_density(frame, centroids)
            display = draw_zone_grid(annotated, density_grid)
        elif view_mode == "All Layers":
            display, _ = generate_heatmap(annotated, centroids)
            density_grid = compute_zone_density(frame, centroids)
            display = draw_zone_grid(display, density_grid, alpha=0.25)
        else:
            display = annotated

        # ── Stats ──────────────────────────────────────────────
        peak_count   = max(peak_count, count)
        running_sum += count
        running_n   += 1
        avg_count    = running_sum / running_n
        record_count(count)

        # ── Alert ──────────────────────────────────────────────
        evaluate_alert(count, level)

        # ── Render ─────────────────────────────────────────────
        video_placeholder.image(bgr_to_rgb(display), channels="RGB", use_container_width=True)

        status_placeholder.markdown(
            f"<div style='background:#0d1117;border:1px solid #1e2a38;border-radius:6px;"
            f"padding:8px 14px;font-family:Share Tech Mono,monospace;font-size:0.78rem;color:#3d5068;'>"
            f"FRAME {frame_idx} · MODE: {view_mode.upper()} · CONFIDENCE ≥ {conf_thresh:.0%}"
            f"</div>",
            unsafe_allow_html=True,
        )

        count_placeholder.markdown(metric_card("PEOPLE NOW", count, hex_color), unsafe_allow_html=True)
        level_placeholder.markdown(metric_card("DENSITY", f"{ICONS[level]} {level}", hex_color), unsafe_allow_html=True)
        peak_placeholder.markdown(metric_card("PEAK COUNT", peak_count, "#7eb8f7"), unsafe_allow_html=True)
        avg_placeholder.markdown(metric_card("AVG COUNT", f"{avg_count:.1f}", "#7eb8f7"), unsafe_allow_html=True)

        alert_placeholder.markdown(render_alert_log(), unsafe_allow_html=True)

        t_hist, c_hist = get_history()
        if c_hist:
            df = pd.DataFrame({"Time": t_hist, "People": c_hist})
            chart_placeholder.line_chart(df.set_index("Time"), color="#7eb8f7", height=180)

        time.sleep(0.03)


# ─────────────────────────────────────────────────────────────
# INPUT ROUTING
# ─────────────────────────────────────────────────────────────
if source == "📷 Webcam":
    st.info("📷 Webcam mode — click **Start** to begin. Ensure camera access is allowed.")

    if st.button("▶ Start Webcam", type="primary"):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("❌ Could not access webcam. Check permissions.")
        else:
            try:
                process_stream(cap, is_video_file=False)
            finally:
                cap.release()

else:  # Upload Video
    uploaded = st.file_uploader(
        "📂 Upload a video file", type=["mp4", "avi", "mov", "mkv", "webm"]
    )

    if uploaded:
        # Save to temp file (OpenCV needs a file path)
        suffix = os.path.splitext(uploaded.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        st.success(f"✅ Loaded: **{uploaded.name}**")

        if st.button("▶ Start Analysis", type="primary"):
            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                st.error("❌ Could not open video file.")
            else:
                try:
                    process_stream(cap, is_video_file=True)
                finally:
                    cap.release()
                    os.unlink(tmp_path)
    else:
        video_placeholder.markdown(
            "<div style='background:#0d1117;border:2px dashed #1e2a38;border-radius:10px;"
            "height:340px;display:flex;align-items:center;justify-content:center;"
            "color:#3d5068;font-size:1.1rem;letter-spacing:2px;'>UPLOAD A VIDEO TO BEGIN</div>",
            unsafe_allow_html=True,
        )
