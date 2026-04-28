import cv2
import asyncio
import time
import json
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import os
import tempfile
import shutil

from detector import detect_people
from heatmap import generate_heatmap
from alerts import evaluate_alert, get_alert_log, reset_log, ICONS
from utils import resize_frame, compute_zone_density, draw_zone_grid, record_count, get_history

app = FastAPI(title="Crowd Density Backend")

# Ensure frontend directory exists
os.makedirs("frontend", exist_ok=True)
app.mount("/static", StaticFiles(directory="frontend"), name="static")

# State
class AppState:
    def __init__(self):
        self.view_mode = "Detection Boxes" # options: "Detection Boxes", "Heatmap Overlay", "Zone Grid", "All Layers"
        self.conf_thresh = 0.4
        self.frame_skip = 1
        self.danger_thresh = 50
        self.is_running = False
        self.source = None # Default to no source so page loads instantly
        self.cap = None
        self.active_websockets = []
        
        self.frame_idx = 0
        self.peak_count = 0
        self.running_sum = 0
        self.running_n = 0
        self.loop = None

state = AppState()

@app.on_event("startup")
async def startup_event():
    state.loop = asyncio.get_running_loop()

async def broadcast_metrics(data: dict):
    for ws in list(state.active_websockets):
        try:
            await ws.send_json(data)
        except Exception:
            state.active_websockets.remove(ws)

def process_frame_generator():
    while state.is_running and state.cap and state.cap.isOpened():
        ret, frame = state.cap.read()
        if not ret:
            if isinstance(state.source, str):
                state.cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # loop video
                continue
            else:
                break
                
        state.frame_idx += 1
        if state.frame_idx % state.frame_skip != 0:
            continue
            
        frame = resize_frame(frame)
        
        annotated, count, centroids, level, rgb_color, inference_ms = detect_people(frame, conf_thresh=state.conf_thresh)
        hex_color = "#{:02x}{:02x}{:02x}".format(*rgb_color)
        
        if state.view_mode == "Heatmap Overlay":
            display, _ = generate_heatmap(annotated, centroids)
        elif state.view_mode == "Zone Grid":
            density_grid = compute_zone_density(frame, centroids)
            display = draw_zone_grid(annotated, density_grid)
        elif state.view_mode == "All Layers":
            display, _ = generate_heatmap(annotated, centroids)
            density_grid = compute_zone_density(frame, centroids)
            display = draw_zone_grid(display, density_grid, alpha=0.25)
        else:
            display = annotated

        state.peak_count = max(state.peak_count, count)
        state.running_sum += count
        state.running_n += 1
        avg_count = state.running_sum / state.running_n
        
        record_count(count)
        evaluate_alert(count, level)
        
        logs = get_alert_log()
        t_hist, c_hist = get_history()

        # Send metrics
        metrics = {
            "count": count,
            "level": level,
            "color": hex_color,
            "peak": state.peak_count,
            "avg": round(avg_count, 1),
            "frame": state.frame_idx,
            "logs": logs[:8],
            "history": c_hist
        }
        
        # We need to run the async broadcast in the event loop
        if state.loop:
            asyncio.run_coroutine_threadsafe(broadcast_metrics(metrics), state.loop)

        ret, buffer = cv2.imencode('.jpg', display)
        if not ret:
            continue
            
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
               
        # Small sleep to yield control
        time.sleep(0.01)

@app.get("/")
def read_root():
    with open("frontend/index.html", "r", encoding="utf-8") as f:
        html_content = f.read()
    from fastapi.responses import HTMLResponse
    return HTMLResponse(content=html_content, status_code=200)

@app.get("/api/video_feed")
def video_feed():
    if state.cap:
        state.cap.release()
    state.is_running = True
    if state.source is not None:
        state.cap = cv2.VideoCapture(state.source)
    else:
        state.cap = None
    return StreamingResponse(process_frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.post("/api/upload_video")
async def upload_video(file: UploadFile = File(...)):
    # Save to temp file
    suffix = os.path.splitext(file.filename)[1]
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    with open(tmp.name, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    state.source = tmp.name
    if state.cap:
        state.cap.release()
        state.cap = None
        
    # Reset tracking metrics
    state.frame_idx = 0
    state.peak_count = 0
    state.running_sum = 0
    state.running_n = 0
    
    return {"success": True, "filename": file.filename}

@app.websocket("/api/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    state.active_websockets.append(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)
            action = msg.get("action")
            
            if action == "set_view_mode":
                state.view_mode = msg.get("mode")
            elif action == "set_conf_thresh":
                state.conf_thresh = float(msg.get("value"))
            elif action == "set_danger_thresh":
                state.danger_thresh = int(msg.get("value"))
            elif action == "set_frame_skip":
                state.frame_skip = int(msg.get("value"))
            elif action == "set_source":
                source_type = msg.get("type")
                if source_type == "webcam":
                    state.source = 0
                elif source_type == "none":
                    state.source = None
                
                # Reset metrics
                state.frame_idx = 0
                state.peak_count = 0
                state.running_sum = 0
                state.running_n = 0
                
                # Close the old stream, a new request to /api/video_feed will open the new source
                if state.cap:
                    state.cap.release()
                    state.cap = None
                
    except WebSocketDisconnect:
        state.active_websockets.remove(websocket)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8501, reload=True)
