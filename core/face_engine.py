"""
core/face_engine.py
Face detection and 478-point facial landmark extraction via MediaPipe Face Mesh.

Provides:
  - FaceLandmarks dataclass with convenient named groups
  - FaceEngine class wrapping MediaPipe with frame-level caching
"""

import mediapipe as mp
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ── MediaPipe landmark indices ──────────────────────────────────────────────
# Eye landmarks (MediaPipe 478-point model)
LEFT_EYE  = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE = [33,  7,   163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

# 6-point subsets used for EAR computation
LEFT_EAR_IDX  = [362, 385, 387, 263, 373, 380]   # P1..P6
RIGHT_EAR_IDX = [33,  160, 158, 133, 153, 144]

# Iris centres
LEFT_IRIS  = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

# Mouth landmarks (MAR)
MOUTH_IDX = [61, 291, 39, 181, 0, 17, 269, 405]   # outer lip 8-pt ring

# Lip inner corners for talking detection
LIPS_UPPER = [13, 14]
LIPS_LOWER = [17, 18]

# Nose tip and chin for head-pose reference
NOSE_TIP   = 1
CHIN       = 199
LEFT_EYE_CORNER  = 263
RIGHT_EYE_CORNER = 33
LEFT_MOUTH_CORNER  = 291
RIGHT_MOUTH_CORNER = 61

# 3-D model reference points (generic face, metres)
FACE_3D_REF = np.array([
    [0.0,      0.0,     0.0  ],   # Nose tip
    [0.0,     -0.330,  -0.065],   # Chin
    [-0.225,   0.170,  -0.135],   # Left eye corner
    [ 0.225,   0.170,  -0.135],   # Right eye corner
    [-0.150,  -0.150,  -0.125],   # Left mouth corner
    [ 0.150,  -0.150,  -0.125],   # Right mouth corner
], dtype=np.float64)


@dataclass
class FaceLandmarks:
    """Holds landmark arrays for one detected face."""
    raw: np.ndarray                     # (478, 3) normalised coords
    h: int                              # frame height
    w: int                              # frame width

    def px(self, idx: int) -> tuple[int, int]:
        """Pixel coords (x, y) for a single landmark index."""
        lm = self.raw[idx]
        return int(lm[0] * self.w), int(lm[1] * self.h)

    def px_arr(self, indices: list[int]) -> np.ndarray:
        """Pixel coords array for a list of indices, shape (N, 2)."""
        pts = self.raw[indices, :2]
        return (pts * [self.w, self.h]).astype(np.float32)

    def left_eye_pts(self)  -> np.ndarray: return self.px_arr(LEFT_EAR_IDX)
    def right_eye_pts(self) -> np.ndarray: return self.px_arr(RIGHT_EAR_IDX)
    def mouth_pts(self)     -> np.ndarray: return self.px_arr(MOUTH_IDX)
    def left_iris_pts(self) -> np.ndarray: return self.px_arr(LEFT_IRIS)
    def right_iris_pts(self)-> np.ndarray: return self.px_arr(RIGHT_IRIS)

    def head_pose_2d(self) -> np.ndarray:
        """6 reference points in image coords for solvePnP."""
        indices = [NOSE_TIP, CHIN, LEFT_EYE_CORNER,
                   RIGHT_EYE_CORNER, LEFT_MOUTH_CORNER, RIGHT_MOUTH_CORNER]
        return self.px_arr(indices).astype(np.float64)

    def face_bbox(self) -> tuple[int, int, int, int]:
        """Bounding box (x1, y1, x2, y2) in pixels."""
        pts = self.raw[:, :2] * [self.w, self.h]
        x1, y1 = pts.min(axis=0).astype(int)
        x2, y2 = pts.max(axis=0).astype(int)
        return x1, y1, x2, y2


class FaceEngine:
    """
    Wraps MediaPipe Face Mesh.
    Call process(frame) each tick; returns Optional[FaceLandmarks].
    """

    def __init__(self, max_faces: int = 1, min_detection_confidence: float = 0.6,
                 min_tracking_confidence: float = 0.6, refine_landmarks: bool = True):
        self._mp_mesh = mp.solutions.face_mesh
        self._mesh = self._mp_mesh.FaceMesh(
            max_num_faces=max_faces,
            refine_landmarks=refine_landmarks,          # enables iris landmarks 468-477
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._last: Optional[FaceLandmarks] = None

    def process(self, frame_bgr: np.ndarray) -> Optional[FaceLandmarks]:
        """
        Process one BGR frame.
        Returns FaceLandmarks for the first detected face, or None.
        """
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._mesh.process(rgb)

        if not results.multi_face_landmarks:
            self._last = None
            return None

        lm = results.multi_face_landmarks[0].landmark
        raw = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
        self._last = FaceLandmarks(raw=raw, h=h, w=w)
        return self._last

    @property
    def last(self) -> Optional[FaceLandmarks]:
        return self._last

    def close(self):
        self._mesh.close()


# avoid cv2 import at module level — import lazily to keep engine testable
import cv2
