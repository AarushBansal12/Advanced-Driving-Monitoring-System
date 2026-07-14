"""
ui/dashboard.py
Renders a live HUD overlay on the camera frame.

Layout:
  Top-left  — status badges (eyes / yawn / head / gaze / distraction)
  Top-right — fatigue score gauge
  Bottom    — metric bar (EAR, MAR, PERCLOS, pitch, yaw)
"""

import cv2
import numpy as np
from core.algorithms import DetectionResult


# ── Colour palette (BGR) ────────────────────────────────────────────────────
C_GREEN  = (80,  200, 80)
C_AMBER  = (0,   180, 240)
C_RED    = (60,   60, 220)
C_WHITE  = (240, 240, 240)
C_BLACK  = (10,   10,  10)
C_DARK   = (30,   30,  30)
C_BLUE   = (200, 130,  50)
C_GRAY   = (120, 120, 120)

FONT     = cv2.FONT_HERSHEY_SIMPLEX
FONT_SM  = 0.45
FONT_MD  = 0.58
FONT_LG  = 0.80


def _alpha_rect(img: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                colour: tuple, alpha: float = 0.55):
    """Draw a semi-transparent filled rectangle."""
    sub = img[y1:y2, x1:x2]
    overlay = np.full_like(sub, colour, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, sub, 1 - alpha, 0, sub)
    img[y1:y2, x1:x2] = sub


def _badge(img, text, x, y, ok: bool, width: int = 190):
    """Coloured status badge."""
    colour = C_GREEN if ok else C_RED
    _alpha_rect(img, x, y, x + width, y + 26, C_DARK, 0.6)
    cv2.rectangle(img, (x, y), (x + width, y + 26), colour, 1)
    cv2.putText(img, text, (x + 6, y + 17), FONT, FONT_SM, colour, 1, cv2.LINE_AA)


def _metric_bar(img, label: str, value: float, lo: float, hi: float,
                x: int, y: int, w: int = 140, danger_hi: bool = True):
    """Horizontal metric bar with label and value."""
    ratio  = max(0.0, min(1.0, (value - lo) / (hi - lo + 1e-6)))
    filled = int(w * ratio)
    colour = (C_RED if (danger_hi and ratio > 0.75) or
              (not danger_hi and ratio < 0.25) else
              C_AMBER if ratio > 0.50 else C_GREEN)

    cv2.rectangle(img, (x, y), (x + w, y + 12), C_DARK, -1)
    cv2.rectangle(img, (x, y), (x + filled, y + 12), colour, -1)
    cv2.rectangle(img, (x, y), (x + w, y + 12), C_GRAY, 1)
    cv2.putText(img, f"{label}: {value:.2f}", (x, y - 3), FONT, FONT_SM, C_WHITE, 1, cv2.LINE_AA)


class Dashboard:
    """Renders all HUD elements onto a copy of the frame."""

    def render(self, frame: np.ndarray, r: DetectionResult, fps: float) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]

        self._draw_status_panel(out, r)
        self._draw_fatigue_gauge(out, r.fatigue_score, w)
        self._draw_metrics_bar(out, r, h, w)
        self._draw_alerts(out, r, h, w)
        self._draw_fps(out, fps, w)

        return out

    # ── Panels ────────────────────────────────────────────────────────────

    def _draw_status_panel(self, img, r: DetectionResult):
        """Left-column badges."""
        x, y0, dy = 10, 10, 32
        badges = [
            ("Eyes open",       r.eyes_closed       is False),
            ("Awake (PERCLOS)", not r.perclos_alert),
            ("Not yawning",     not r.yawning),
            ("Head stable",     not r.head_nodding and not r.head_sideways),
            ("Gaze on road",    not r.gaze_off_road),
            ("No phone",        not r.phone_detected),
            ("Not eating",      not r.eating_detected),
        ]
        for label, ok in badges:
            status = label if ok else f"! {label.upper()}"
            _badge(img, status, x, y0, ok)
            y0 += dy

    def _draw_fatigue_gauge(self, img, score: float, frame_w: int):
        """Circular-style fatigue score in top-right."""
        cx, cy, r = frame_w - 70, 70, 55
        # Background circle
        cv2.circle(img, (cx, cy), r, C_DARK, -1)
        cv2.circle(img, (cx, cy), r, C_GRAY, 1)

        # Arc fill
        angle = int(score / 100 * 270)          # 0–270 degrees
        colour = C_GREEN if score < 30 else C_AMBER if score < 65 else C_RED
        cv2.ellipse(img, (cx, cy), (r - 6, r - 6), -135, 0, angle, colour, 6)

        # Score text
        label = f"{int(score)}"
        (tw, _th), _ = cv2.getTextSize(label, FONT, FONT_LG, 2)
        cv2.putText(img, label, (cx - tw // 2, cy + 8), FONT, FONT_LG, colour, 2, cv2.LINE_AA)
        cv2.putText(img, "fatigue", (cx - 22, cy + 24), FONT, FONT_SM, C_WHITE, 1, cv2.LINE_AA)

    def _draw_metrics_bar(self, img, r: DetectionResult, fh: int, fw: int):
        """Bottom strip with numeric metric bars."""
        _alpha_rect(img, 0, fh - 80, fw, fh, C_DARK, 0.65)

        metrics = [
            ("EAR",     r.avg_ear,   0.0,  0.40, False),   # danger = low
            ("MAR",     r.mar,       0.0,  0.80, True),
            ("PERCLOS", r.perclos,   0.0,  0.30, True),
            ("Pitch",   abs(r.pitch),0.0,  35.0, True),
            ("Yaw",     abs(r.yaw),  0.0,  40.0, True),
            ("Blinks",  float(r.blink_count % 30), 0, 30, False),
        ]
        slot_w = fw // len(metrics)
        for i, (label, val, lo, hi, danger_hi) in enumerate(metrics):
            _metric_bar(img, label, val, lo, hi,
                        x=10 + i * slot_w, y=fh - 45,
                        w=slot_w - 18, danger_hi=danger_hi)

        # Blink info
        cv2.putText(img,
            f"Blinks: {r.blink_count}  |  Last blink: {r.blink_duration_ms:.0f} ms",
            (10, fh - 8), FONT, FONT_SM, C_WHITE, 1, cv2.LINE_AA)

    def _draw_alerts(self, img, r: DetectionResult, fh: int, fw: int):
        """Full-width flashing alert banner."""
        alerts = []
        if r.fatigue_score > 65:     alerts.append("DROWSY - PLEASE PULL OVER")
        elif r.perclos_alert:        alerts.append("HIGH EYE CLOSURE - TAKE A BREAK")
        elif r.yawning:              alerts.append("YAWNING DETECTED")
        elif r.head_nodding:         alerts.append("HEAD NODDING - STAY ALERT")
        elif r.gaze_off_road:        alerts.append("EYES OFF ROAD")
        elif r.phone_detected:       alerts.append("PHONE USE DETECTED")
        elif r.eating_detected:      alerts.append("EATING DETECTED")

        if not alerts:
            return

        flash = (int(cv2.getTickCount() / cv2.getTickFrequency() * 2) % 2 == 0)
        if not flash:
            return

        msg    = alerts[0]
        colour = C_RED if r.fatigue_score > 65 else C_AMBER
        _alpha_rect(img, 0, fh // 2 - 28, fw, fh // 2 + 28, C_BLACK, 0.75)
        cv2.rectangle(img, (0, fh // 2 - 28), (fw, fh // 2 + 28), colour, 2)
        (tw, _th), _ = cv2.getTextSize(msg, FONT, FONT_LG, 2)
        cv2.putText(img, msg, ((fw - tw) // 2, fh // 2 + 10),
                    FONT, FONT_LG, colour, 2, cv2.LINE_AA)

    def _draw_fps(self, img, fps: float, fw: int):
        cv2.putText(img, f"{fps:.1f} FPS", (fw - 90, 15),
                    FONT, FONT_SM, C_GRAY, 1, cv2.LINE_AA)
