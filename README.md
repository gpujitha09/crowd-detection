# 👥 Real-Time Crowd Density Detection
### YOLOv8 · OpenCV · Streamlit · Python

---

## 📁 Project Files

```
crowd_detection/
├── app.py                  ← Main Streamlit dashboard (RUN THIS)
├── detector.py             ← YOLOv8 person detection engine
├── heatmap.py              ← Gaussian density heatmap generator
├── alerts.py               ← Alert threshold system + log
├── utils.py                ← Frame helpers, zone grid, history tracker
├── requirements.txt        ← All pip dependencies
├── dashboard_preview.html  ← Static UI preview (open in browser)
└── README.md
```

---

## ⚡ Setup & Run (Step by Step)

### Step 1 — Make sure Python is installed
```
Python 3.9 or higher required
Download from: https://www.python.org/downloads/
```

### Step 2 — Open terminal in this folder
```
In VS Code: Terminal → New Terminal
```

### Step 3 — Create a virtual environment (Recommended)
```bash
python -m venv venv

# Activate — Windows:
venv\Scripts\activate

# Activate — Mac/Linux:
source venv/bin/activate
```

### Step 4 — Install all dependencies
```bash
pip install -r requirements.txt
```
> YOLOv8 model (~6 MB) downloads automatically on first run.

### Step 5 — Run the app
```bash
streamlit run app.py
```

### Step 6 — Open browser
```
http://localhost:8501
```

---

## 🎮 How to Use

| Action | How |
|---|---|
| Webcam | Sidebar → 📷 Webcam → ▶ Start Webcam |
| Video File | Sidebar → 🎥 Upload Video → upload → ▶ Start Analysis |
| Change View | Sidebar → View Mode buttons |
| Tune sensitivity | Confidence / Threshold sliders |

---

## 🟢 Density Levels

| Level | Count | Action |
|---|---|---|
| 🟢 LOW | 0–10 | All clear |
| 🟡 MODERATE | 11–30 | Monitor area |
| 🟠 HIGH | 31–50 | Crowd control |
| 🔴 DANGER | 51+ | Immediate action |

---

## 🔧 Customisation

- **Better accuracy** → change `yolov8n.pt` → `yolov8s.pt` in `detector.py`
- **Heatmap spread** → change `radius=60` in `heatmap.py`
- **Zone grid** → change `grid=(3,3)` in `utils.py`

---

## ❓ Troubleshooting

**Webcam not opening?** → Allow camera permissions in OS settings  
**ModuleNotFoundError?** → Re-run `pip install -r requirements.txt`  
**Slow performance?** → Increase Frame Skip slider in sidebar

---

## 📄 License
MIT — free for academic and commercial use.
