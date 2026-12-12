"""MediaPipe Face Landmarker tessellation overlay (Mode B)."""

import os
import time
import urllib.request
import cv2
import numpy as np

FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
PURPLE = (255, 130, 175)


class FaceMeshOverlay:
    """Lazy-loaded MediaPipe Face Landmarker in VIDEO mode."""

    def __init__(self, model_path: str = "models/face_landmarker.task") -> None:
        self.model_path = model_path
        self._landmarker = None
        self._connections = None
        self._last_ts_ms = 0
        self.last_iris_and_yaw: tuple[tuple[float, float], tuple[float, float], float] | None = None

    def _ensure_loaded(self) -> None:
        if self._landmarker is not None:
            return
        if not os.path.exists(self.model_path):
            os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
            urllib.request.urlretrieve(FACE_MODEL_URL, self.model_path)

        import mediapipe as mp

        base_options = mp.tasks.BaseOptions(model_asset_path=self.model_path)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=2,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._connections = mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Detect face landmarks and draw purple tessellation lines on a copy of frame."""
        self._ensure_loaded()
        import mediapipe as mp

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        now_ms = int(time.monotonic() * 1000)
        ts_ms = max(now_ms, self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms

        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        if not result.face_landmarks:
            self.last_iris_and_yaw = None
            return frame

        out = frame.copy()
        first_lms = result.face_landmarks[0]
        if len(first_lms) > 473:
            l_iris = (float(first_lms[468].x * w), float(first_lms[468].y * h))
            r_iris = (float(first_lms[473].x * w), float(first_lms[473].y * h))
            # Approximate yaw from nose tip (1) relative to outer eye corners (33, 263)
            lx, rx, nx = first_lms[33].x, first_lms[263].x, first_lms[1].x
            span = max(abs(rx - lx), 1e-4)
            yaw_deg = float(np.clip(((nx - 0.5 * (lx + rx)) / span) * 90.0, -45.0, 45.0))
            self.last_iris_and_yaw = (l_iris, r_iris, yaw_deg)
        else:
            self.last_iris_and_yaw = None

        for landmarks in result.face_landmarks:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
            for conn in self._connections:
                p1 = pts[conn.start]
                p2 = pts[conn.end]
                if 0 <= p1[0] < w and 0 <= p1[1] < h and 0 <= p2[0] < w and 0 <= p2[1] < h:
                    cv2.line(out, p1, p2, PURPLE, 1, cv2.LINE_AA)
        return out

    def close(self) -> None:
        """Release MediaPipe landmarker resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
