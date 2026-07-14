"""
config.py
Centralised tuning knobs for the ADMS.
Import this in any module that needs threshold values.

Tune these FIRST if you see false positives or missed detections.
"""

# ── Camera / capture ────────────────────────────────────────────────────────
CAMERA_INDEX     = 0          # webcam index (0 = default)
CAMERA_WIDTH     = 1280
CAMERA_HEIGHT    = 720
TARGET_FPS       = 30

# ── MediaPipe Face Mesh ──────────────────────────────────────────────────────
MEDIAPIPE_MIN_DETECTION_CONF = 0.6
MEDIAPIPE_MIN_TRACKING_CONF  = 0.6

# ── EAR — Eye Aspect Ratio ───────────────────────────────────────────────────
EAR_CLOSED_THRESH   = 0.21    # below this = eye closed
EAR_BLINK_MIN_FRAMES = 2      # at least N frames closed to count as a blink

# ── PERCLOS ───────────────────────────────────────────────────────────────────
PERCLOS_WINDOW_SEC  = 60      # rolling window
PERCLOS_ALERT_PCT   = 0.20    # 20 % closure in window → fatigued

# ── MAR — Mouth Aspect Ratio ─────────────────────────────────────────────────
MAR_YAWN_THRESH     = 0.60    # above = open mouth
YAWN_CONSEC_FRAMES  = 15      # frames to confirm yawn (~0.5 s @ 30 fps)

# ── Head Pose ─────────────────────────────────────────────────────────────────
HEAD_PITCH_DOWN     = 15.0    # degrees forward tilt
HEAD_PITCH_UP       = 10.0    # degrees backward tilt
HEAD_YAW_THRESH     = 25.0    # degrees side turn

# ── Gaze ─────────────────────────────────────────────────────────────────────
GAZE_OFF_THRESH     = 0.35    # iris offset ratio
GAZE_OFF_FRAMES     = 20      # consecutive off-road frames

# ── Fatigue Score ─────────────────────────────────────────────────────────────
FATIGUE_SMOOTHING   = 0.85    # EMA alpha (higher = slower response)
FATIGUE_ALERT_SCORE = 65      # 0–100 threshold for major alert

# ── Alerts ────────────────────────────────────────────────────────────────────
ALERT_COOLDOWNS = {
    "drowsy":   8.0,
    "perclos": 12.0,
    "yawn":     6.0,
    "nod":      5.0,
    "gaze":     4.0,
    "phone":    6.0,
    "eating":   8.0,
}

# ── Reports ───────────────────────────────────────────────────────────────────
REPORT_DIR           = "reports"
REPORT_SAMPLE_INTERVAL_SEC = 1.0
