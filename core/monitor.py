"""
core/monitor.py
ADMSMonitor — orchestrates camera loop, all detectors, dashboard and alerts.
"""

import cv2
import time
import os
import numpy as np
from datetime import datetime
from typing import Union

from core.face_engine import FaceEngine
from core.algorithms import (
    EyeDetector, PerclosCalculator, MouthDetector,
    HeadPoseEstimator, GazeEstimator, DistractionDetector,
    FatigueScorer, DetectionResult,
)
from ui.dashboard import Dashboard
from ui.alert import AlertManager
from reports.trip_report import TripReport


class ADMSMonitor:
    """
    Main controller.

    Args:
        source: camera index (int) or video file path (str)
        show_dashboard: render the annotated OpenCV window
        report_dir: where to save PDF trip reports
        fps_limit: target processing FPS
    """

    def __init__(self, source: Union[int, str] = 0,
                 show_dashboard: bool = True,
                 report_dir: str = "reports",
                 fps_limit: int = 30):
        self._source        = source
        self._show_dash     = show_dashboard
        self._report_dir    = report_dir
        self._fps_limit     = fps_limit
        self._frame_delay   = 1.0 / fps_limit

        # Component init
        self._face     = FaceEngine()
        self._eye_det  = EyeDetector(fps=fps_limit)
        self._perclos  = PerclosCalculator(fps=fps_limit)
        self._mouth    = MouthDetector()
        self._pose     = HeadPoseEstimator()
        self._gaze     = GazeEstimator()
        self._distract = DistractionDetector()
        self._scorer   = FatigueScorer()

        self._dashboard = Dashboard() if show_dashboard else None
        self._alert_mgr = AlertManager()
        self._report    = TripReport()

        self._cap: cv2.VideoCapture = None
        self._running = False
        self._frame_count = 0
        self._trip_start  = None

    # ── Public API ────────────────────────────────────────────────────────

    def run(self):
        self._cap = cv2.VideoCapture(self._source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self._source}")

        # Try to set camera resolution
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        actual_fps = self._cap.get(cv2.CAP_PROP_FPS) or self._fps_limit
        self._eye_det  = EyeDetector(fps=actual_fps)
        self._perclos  = PerclosCalculator(fps=actual_fps)

        self._running    = True
        self._trip_start = datetime.now()
        prev_time        = time.time()

        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                print("End of video stream.")
                break

            # FPS throttle
            now   = time.time()
            delta = now - prev_time
            if delta < self._frame_delay:
                time.sleep(self._frame_delay - delta)
            prev_time = time.time()
            fps_actual = 1.0 / max(delta, 1e-6)

            result = self._process_frame(frame, fps_actual)
            self._report.record(result, now - self._trip_start.timestamp())

            if self._show_dash and self._dashboard:
                annotated = self._dashboard.render(frame, result, fps_actual)
                cv2.imshow("ADMS — Advanced Driver Monitoring System", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self._save_snapshot(frame)
                elif key == ord('r'):
                    self._reset_stats()

            self._frame_count += 1

        self.shutdown()

    def shutdown(self):
        self._running = False
        if self._cap:
            self._cap.release()
        if self._show_dash:
            cv2.destroyAllWindows()
        self._face.close()
        self._alert_mgr.stop()

        os.makedirs(self._report_dir, exist_ok=True)
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self._report_dir, f"trip_{ts}.pdf")
        self._report.save(path, trip_start=self._trip_start)
        print(f"Report saved → {path}")

    # ── Internal ──────────────────────────────────────────────────────────

    def _process_frame(self, frame: np.ndarray, fps: float) -> DetectionResult:
        result = DetectionResult()
        lm = self._face.process(frame)

        if lm is None:
            # No face — could be driver out of view
            result.gaze_off_road = True
            result.fatigue_score = self._scorer.update(result, fps)
            self._alert_mgr.evaluate(result)
            return result

        # 1 & 2 — EAR + PERCLOS
        eye_data = self._eye_det.update(lm)
        result.left_ear         = eye_data["left_ear"]
        result.right_ear        = eye_data["right_ear"]
        result.avg_ear          = eye_data["avg_ear"]
        result.eyes_closed      = eye_data["eyes_closed"]
        result.blink_count      = eye_data["blink_count"]
        result.blink_duration_ms= eye_data["blink_duration_ms"]
        result.perclos          = self._perclos.update(result.eyes_closed)
        result.perclos_alert    = result.perclos >= 0.20

        # 3 — MAR + yawn
        mouth_data = self._mouth.update(lm)
        result.mar              = mouth_data["mar"]
        result.yawning          = mouth_data["yawning"]
        result.yawn_count       = mouth_data["yawn_count"]
        result.talking_detected = mouth_data["talking_detected"]

        # 4 — Head pose
        pose_data = self._pose.update(lm)
        result.pitch            = pose_data["pitch"]
        result.yaw              = pose_data["yaw"]
        result.roll             = pose_data["roll"]
        result.head_nodding     = pose_data["head_nodding"]
        result.head_sideways    = pose_data["head_sideways"]

        # 5 — Gaze
        gaze_data = self._gaze.update(lm)
        result.gaze_x           = gaze_data["gaze_x"]
        result.gaze_y           = gaze_data["gaze_y"]
        result.gaze_off_road    = gaze_data["gaze_off_road"]

        # 6 — Distraction
        dist_data = self._distract.update(
            result.pitch, result.yaw,
            result.gaze_x, result.gaze_y,
            result.talking_detected, result.mar,
        )
        result.phone_detected   = dist_data["phone_detected"]
        result.eating_detected  = dist_data["eating_detected"]

        # 7 — Fatigue score
        result.fatigue_score = self._scorer.update(result, fps)

        # Trigger alerts
        self._alert_mgr.evaluate(result)

        return result

    def _save_snapshot(self, frame: np.ndarray):
        os.makedirs("snapshots", exist_ok=True)
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = os.path.join("snapshots", f"snap_{ts}.jpg")
        cv2.imwrite(path, frame)
        print(f"Snapshot saved → {path}")

    def _reset_stats(self):
        self._eye_det.reset()
        self._perclos.reset()
        self._mouth.reset()
        self._gaze.reset()
        self._scorer.reset()
        self._report.reset()
        self._trip_start = datetime.now()
        print("Trip statistics reset.")
