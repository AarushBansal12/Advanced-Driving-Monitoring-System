# Advanced Driver Monitoring System (ADMS)

A real-time Python system that detects driver drowsiness and distraction using
MediaPipe Face Mesh, OpenCV, and a weighted fatigue scoring engine.

---

## Features

| # | Feature | Method |
|---|---------|--------|
| 1 | Face detection & landmarks | MediaPipe Face Mesh (478 pts, iris enabled) |
| 2 | EAR + Blink duration + PERCLOS | Scipy euclidean, rolling 60-second window |
| 3 | MAR + Continuous yawn analysis | 8-point lip ring, frame counter |
| 4 | Head pose estimation | OpenCV solvePnP (pitch / yaw / roll) |
| 5 | Gaze estimation (road vs. away) | Iris centre relative to eye corners |
| 6 | Distraction detection | Rule-based (phone, eating, talking heuristics) |
| 7 | Weighted fatigue score (0–100) | EMA-smoothed multi-signal fusion |
| 8 | Live dashboard | OpenCV HUD with badges, bars, gauge, alerts |
| 9 | Trip summary PDF report | fpdf2 with metrics, event log, timeline |

---

## Project Structure

```
adms/
├── main.py                  ← Entry point
├── config.py                ← All tuneable thresholds
├── requirements.txt
├── core/
│   ├── face_engine.py       ← MediaPipe wrapper + landmark groups
│   ├── algorithms.py        ← EAR, PERCLOS, MAR, head pose, gaze, distraction, scorer
│   └── monitor.py           ← Orchestrator — camera loop + component wiring
├── ui/
│   ├── dashboard.py         ← Live HUD overlay renderer
│   └── alert.py             ← Audio alerts (pygame) with cooldowns
└── reports/
    └── trip_report.py       ← Frame recorder + PDF/JSON exporter
```

---

## Installation

```bash
# 1. Clone / copy the project folder
cd adms

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download MediaPipe models (auto-downloaded on first run)
```

> **Python version**: 3.9 – 3.12 recommended.
> MediaPipe does not yet support Python 3.13.

---

## Usage

```bash
# Webcam (default camera 0)
python main.py

# Alternate camera
python main.py --camera 1

# Video file
python main.py --video path/to/video.mp4

# Headless (no window, just logs + report)
python main.py --no-dashboard

# Custom report directory
python main.py --report-dir /tmp/adms_reports
```

### Keyboard shortcuts (live window)
| Key | Action |
|-----|--------|
| `Q` | Quit and save trip report |
| `S` | Save snapshot to `snapshots/` |
| `R` | Reset trip statistics |

---

## Tuning Thresholds

Edit `config.py`. The most important values:

| Parameter | Default | Effect |
|-----------|---------|--------|
| `EAR_CLOSED_THRESH` | 0.21 | Lower if too many false blinks |
| `PERCLOS_ALERT_PCT` | 0.20 | Raise for stricter alert |
| `MAR_YAWN_THRESH` | 0.60 | Lower for more sensitive yawn detection |
| `FATIGUE_ALERT_SCORE` | 65 | 0–100; lower for earlier warnings |
| `GAZE_OFF_FRAMES` | 20 | Reduce for faster gaze alerts |

---

## Output

### Live dashboard
- **Top-left** — 7 status badges (green = OK, red = alert)
- **Top-right** — circular fatigue gauge (green → amber → red)
- **Centre** — flashing alert banner when threshold exceeded
- **Bottom** — EAR / MAR / PERCLOS / Pitch / Yaw metric bars

### Trip report PDF
Generated automatically at `reports/trip_YYYYMMDD_HHMMSS.pdf`
- Duration and timestamps
- Colour-coded fatigue level (LOW / MODERATE / HIGH)
- Metric averages and peaks
- Alert event count table
- Chronological alert timeline

---

## Extending the System

**Add object detection (phone, food, seatbelt)**
Replace rule-based `DistractionDetector` with a YOLO model:
```python
from ultralytics import YOLO
model = YOLO("yolov8n.pt")
results = model(frame)
```

**Add drowsiness ML model**
Train a binary classifier on EAR + MAR + pose features extracted per frame
and replace `FatigueScorer` with model inference.

**Add database logging**
In `TripReport.record()`, write to SQLite or PostgreSQL per frame.

---

## Known Limitations

- Gaze estimation works best in frontal camera views (< 20° off-axis).
- Distraction detection (phone/eating) is heuristic — add YOLO for reliability.
- Head-pose accuracy depends on face-model calibration; works best at 60–90 cm.
- Glasses / sunglasses reduce EAR accuracy slightly.
