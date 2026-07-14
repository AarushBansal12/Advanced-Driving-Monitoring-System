"""
core/algorithms.py
All detection algorithms for the ADMS.

Algorithms:
  1. EAR  — Eye Aspect Ratio (blink detection)
  2. PERCLOS — Percentage of Eye Closure over a rolling window
  3. MAR  — Mouth Aspect Ratio (yawn detection)
  4. Head pose — pitch / yaw / roll via solvePnP
  5. Gaze  — iris position relative to eye corners
  6. Distraction — phone / eating / talking heuristics
"""

import cv2
import numpy as np
from collections import deque
from scipy.spatial.distance import euclidean
from dataclasses import dataclass, field
from typing import Optional

from core.face_engine import FaceLandmarks, FACE_3D_REF


# ── Thresholds (tune for your environment) ──────────────────────────────────
EAR_CLOSED_THRESH   = 0.21     # below → eye considered closed
PERCLOS_WINDOW_SEC  = 60       # rolling window in seconds
PERCLOS_ALERT_PCT   = 0.20     # 20 % closure in window → fatigued
MAR_YAWN_THRESH     = 0.60     # above → yawning
YAWN_CONSEC_FRAMES  = 15       # frames to confirm a yawn
HEAD_PITCH_DOWN     = 15.0     # degrees — nodding forward
HEAD_PITCH_UP       = 10.0     # degrees — head tilting back
HEAD_YAW_THRESH     = 25.0     # degrees — looking sideways
GAZE_OFF_THRESH     = 0.35     # iris offset ratio → looking away
GAZE_OFF_FRAMES     = 20       # frames off-road → alert
TALKING_MAR_THRESH  = 0.30     # rapid mouth movement → talking


@dataclass
class DetectionResult:
    """Aggregated output for one frame."""
    # Eye
    left_ear:  float = 0.0
    right_ear: float = 0.0
    avg_ear:   float = 0.0
    eyes_closed: bool = False
    blink_count: int = 0
    blink_duration_ms: float = 0.0

    # PERCLOS
    perclos: float = 0.0          # 0.0–1.0
    perclos_alert: bool = False

    # Mouth
    mar: float = 0.0
    yawning: bool = False
    yawn_count: int = 0

    # Head pose
    pitch: float = 0.0            # + = looking down
    yaw:   float = 0.0            # + = turning right
    roll:  float = 0.0
    head_nodding:  bool = False
    head_sideways: bool = False

    # Gaze
    gaze_x: float = 0.0          # -1 left … +1 right
    gaze_y: float = 0.0          # -1 up  … +1 down
    gaze_off_road: bool = False

    # Distraction
    phone_detected:   bool = False
    eating_detected:  bool = False
    talking_detected: bool = False

    # Composite fatigue score 0–100
    fatigue_score: float = 0.0


class EyeDetector:
    """Computes EAR, blink count and blink duration."""

    def __init__(self, fps: float = 30.0):
        self._fps = fps
        self._blink_count = 0
        self._eye_closed_frames = 0
        self._was_closed = False

    def _ear(self, pts: np.ndarray) -> float:
        """Eye Aspect Ratio from 6 landmark points."""
        # Vertical distances
        v1 = euclidean(pts[1], pts[5])
        v2 = euclidean(pts[2], pts[4])
        # Horizontal distance
        h  = euclidean(pts[0], pts[3])
        return (v1 + v2) / (2.0 * h + 1e-6)

    def update(self, lm: FaceLandmarks) -> dict:
        left_ear  = self._ear(lm.left_eye_pts())
        right_ear = self._ear(lm.right_eye_pts())
        avg_ear   = (left_ear + right_ear) / 2.0
        closed    = avg_ear < EAR_CLOSED_THRESH

        blink_duration_ms = 0.0
        if closed:
            self._eye_closed_frames += 1
        else:
            if self._was_closed and self._eye_closed_frames >= 2:
                self._blink_count += 1
                blink_duration_ms = (self._eye_closed_frames / self._fps) * 1000
            self._eye_closed_frames = 0

        self._was_closed = closed
        return dict(
            left_ear=left_ear,
            right_ear=right_ear,
            avg_ear=avg_ear,
            eyes_closed=closed,
            blink_count=self._blink_count,
            blink_duration_ms=blink_duration_ms,
        )

    def reset(self):
        self._blink_count = 0
        self._eye_closed_frames = 0
        self._was_closed = False


class PerclosCalculator:
    """
    Rolling PERCLOS over a fixed time window.
    Keeps a deque of (is_closed) booleans sized to window_sec * fps.
    """

    def __init__(self, window_sec: float = PERCLOS_WINDOW_SEC, fps: float = 30.0):
        maxlen = int(window_sec * fps)
        self._buf: deque[bool] = deque(maxlen=maxlen)

    def update(self, eyes_closed: bool) -> float:
        self._buf.append(eyes_closed)
        if len(self._buf) == 0:
            return 0.0
        return sum(self._buf) / len(self._buf)

    def reset(self):
        self._buf.clear()


class MouthDetector:
    """Computes MAR and detects sustained yawns and talking."""

    def __init__(self):
        self._yawn_frames = 0
        self._yawn_count  = 0
        self._mar_history: deque[float] = deque(maxlen=10)

    def _mar(self, pts: np.ndarray) -> float:
        """Mouth Aspect Ratio from 8 lip landmark points."""
        # Vertical distances (3 pairs)
        v1 = euclidean(pts[2], pts[6])
        v2 = euclidean(pts[3], pts[5])
        v3 = euclidean(pts[1], pts[7])  # corners vertical proxy
        # Horizontal distance
        h  = euclidean(pts[0], pts[4])
        return (v1 + v2 + v3) / (3.0 * h + 1e-6)

    def update(self, lm: FaceLandmarks) -> dict:
        mar = self._mar(lm.mouth_pts())
        self._mar_history.append(mar)
        yawning = False

        if mar > MAR_YAWN_THRESH:
            self._yawn_frames += 1
            if self._yawn_frames == YAWN_CONSEC_FRAMES:
                self._yawn_count += 1
            yawning = self._yawn_frames >= YAWN_CONSEC_FRAMES
        else:
            self._yawn_frames = 0

        # Talking: rapid low-amplitude mouth movement (not a full yawn)
        mar_variance = np.var(list(self._mar_history)) if len(self._mar_history) > 3 else 0.0
        talking = (mar > TALKING_MAR_THRESH and mar < MAR_YAWN_THRESH
                   and mar_variance > 0.0008)

        return dict(mar=mar, yawning=yawning, yawn_count=self._yawn_count,
                    talking_detected=talking)

    def reset(self):
        self._yawn_frames = 0
        self._yawn_count  = 0
        self._mar_history.clear()


class HeadPoseEstimator:
    """Estimates pitch / yaw / roll using solvePnP."""

    def __init__(self):
        self._camera_matrix: Optional[np.ndarray] = None
        self._dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    def _get_camera_matrix(self, w: int, h: int) -> np.ndarray:
        if self._camera_matrix is None:
            focal = w
            cx, cy = w / 2.0, h / 2.0
            self._camera_matrix = np.array([
                [focal, 0,     cx],
                [0,     focal, cy],
                [0,     0,     1 ],
            ], dtype=np.float64)
        return self._camera_matrix

    def update(self, lm: FaceLandmarks) -> dict:
        h, w = lm.h, lm.w
        pts_2d = lm.head_pose_2d()
        cam    = self._get_camera_matrix(w, h)

        success, rvec, tvec = cv2.solvePnP(
            FACE_3D_REF, pts_2d, cam, self._dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return dict(pitch=0.0, yaw=0.0, roll=0.0,
                        head_nodding=False, head_sideways=False)

        rmat, _ = cv2.Rodrigues(rvec)
        proj     = np.hstack([rmat, tvec])
        _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj)
        pitch = float(euler[0])   # + = looking down
        yaw   = float(euler[1])   # + = turning right
        roll  = float(euler[2])

        return dict(
            pitch=pitch, yaw=yaw, roll=roll,
            head_nodding=pitch  >  HEAD_PITCH_DOWN or pitch < -HEAD_PITCH_UP,
            head_sideways=abs(yaw) > HEAD_YAW_THRESH,
        )


class GazeEstimator:
    """
    Estimates gaze direction using iris centre relative to eye corners.
    Returns a normalised (gaze_x, gaze_y) in [-1, 1] and an off-road flag.
    """

    def __init__(self):
        self._off_frames = 0

    def _iris_ratio(self, eye_pts: np.ndarray, iris_pts: np.ndarray) -> tuple[float, float]:
        """
        eye_pts: 6-point EAR array (P1=left corner, P4=right corner).
        iris_pts: 4 iris landmark pixels → compute centre.
        Returns (ratio_x, ratio_y) each in [0, 1].
        """
        iris_cx = iris_pts[:, 0].mean()
        iris_cy = iris_pts[:, 1].mean()

        left_x  = eye_pts[0][0]
        right_x = eye_pts[3][0]
        top_y   = min(eye_pts[1][1], eye_pts[2][1])
        bot_y   = max(eye_pts[4][1], eye_pts[5][1])

        rx = (iris_cx - left_x) / (right_x - left_x + 1e-6)
        ry = (iris_cy - top_y)  / (bot_y - top_y + 1e-6)
        return rx, ry

    def update(self, lm: FaceLandmarks) -> dict:
        l_rx, l_ry = self._iris_ratio(lm.left_eye_pts(),  lm.left_iris_pts())
        r_rx, r_ry = self._iris_ratio(lm.right_eye_pts(), lm.right_iris_pts())

        gaze_x = ((l_rx + r_rx) / 2.0 - 0.5) * 2   # -1 … +1
        gaze_y = ((l_ry + r_ry) / 2.0 - 0.5) * 2

        off_road = abs(gaze_x) > GAZE_OFF_THRESH or abs(gaze_y) > GAZE_OFF_THRESH
        if off_road:
            self._off_frames += 1
        else:
            self._off_frames = 0

        return dict(gaze_x=gaze_x, gaze_y=gaze_y,
                    gaze_off_road=self._off_frames >= GAZE_OFF_FRAMES)

    def reset(self):
        self._off_frames = 0


class DistractionDetector:
    """
    Rule-based distraction heuristics using head pose + gaze + mouth.
    More advanced systems would add object detection (YOLO) for phone / food.
    """

    def __init__(self):
        self._side_gaze_frames = 0
        self._down_frames      = 0

    def update(self, pitch: float, yaw: float,
               gaze_x: float, gaze_y: float,
               talking: bool, mar: float) -> dict:
        # Phone use: head pitched down + gaze down (looking at lap)
        phone = pitch > 20 and gaze_y > 0.3
        # Eating: exaggerated jaw movement (high MAR variability) with downward gaze
        eating = gaze_y > 0.25 and mar > 0.25 and not talking

        return dict(
            phone_detected=phone,
            eating_detected=eating,
            talking_detected=talking,
        )


class FatigueScorer:
    """
    Fuses all signals into a single fatigue score 0–100.
    Uses a weighted sum with time-decay smoothing.
    """

    _WEIGHTS = dict(
        perclos       = 35,
        yawn_flag     = 20,
        head_nod      = 15,
        gaze_off      = 15,
        blink_slow    = 10,
        distraction   = 5,
    )

    def __init__(self, smoothing: float = 0.85):
        self._score = 0.0
        self._alpha = smoothing      # EMA factor

    def update(self, r: DetectionResult, fps: float) -> float:
        raw = 0.0
        raw += self._WEIGHTS["perclos"]     * min(r.perclos / PERCLOS_ALERT_PCT, 1.0)
        raw += self._WEIGHTS["yawn_flag"]   * (1.0 if r.yawning else 0.0)
        raw += self._WEIGHTS["head_nod"]    * (1.0 if r.head_nodding else 0.0)
        raw += self._WEIGHTS["gaze_off"]    * (1.0 if r.gaze_off_road else 0.0)
        # Slow blink: blink duration > 250 ms is suspicious
        raw += self._WEIGHTS["blink_slow"]  * (1.0 if r.blink_duration_ms > 250 else 0.0)
        raw += self._WEIGHTS["distraction"] * (1.0 if (r.phone_detected or r.eating_detected) else 0.0)

        self._score = self._alpha * self._score + (1 - self._alpha) * raw
        return min(self._score, 100.0)

    def reset(self):
        self._score = 0.0
