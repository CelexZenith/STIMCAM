"""MediaPipe 3D finger-ray selection and Air Tape Measure."""

import os
import time
import urllib.request
import cv2
import numpy as np
from stim_core.calibration import CameraIntrinsics, backproject_pixel, default_intrinsics, project_point

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
CYAN = (255, 220, 60)


def measure_3d_distance_cm(p1: np.ndarray, p2: np.ndarray) -> float:
    """Euclidean distance in centimeters between two 3D points in meters."""
    return float(np.linalg.norm(np.asarray(p2, dtype=np.float64) - np.asarray(p1, dtype=np.float64)) * 100.0)


def cast_finger_ray(
    mcp_uv: tuple[float, float],
    tip_uv: tuple[float, float],
    depth_m: np.ndarray,
    intr: CameraIntrinsics,
    max_steps: int = 40,
) -> tuple[tuple[int, int], np.ndarray] | None:
    """Cast a 2D/3D ray from index MCP -> TIP and sample the scene depth at TIP."""
    h, w = depth_m.shape[:2]
    u = int(np.clip(tip_uv[0], 0, w - 1))
    v = int(np.clip(tip_uv[1], 0, h - 1))
    z = float(depth_m[v, u])
    if z <= 0.05:
        return None
    p3d = backproject_pixel(float(u), float(v), z, intr)
    return (u, v), p3d


class HandMeasureOverlay:
    """Lazy-loaded MediaPipe Hand Landmarker for 3D pinch-to-measure Air Tape Measure."""

    def __init__(self, model_path: str = "models/hand_landmarker.task") -> None:
        self.model_path = model_path
        self._landmarker = None
        self._last_ts_ms = 0
        self.p1: np.ndarray | None = None
        self.p2: np.ndarray | None = None
        self._was_pinched = False

    def _ensure_loaded(self) -> None:
        if self._landmarker is not None:
            return
        if not os.path.exists(self.model_path):
            os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
            urllib.request.urlretrieve(HAND_MODEL_URL, self.model_path)

        import mediapipe as mp

        base_options = mp.tasks.BaseOptions(model_asset_path=self.model_path)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def reset_points(self) -> None:
        self.p1 = None
        self.p2 = None
        self._was_pinched = False

    def update_and_draw(
        self,
        frame: np.ndarray,
        depth_m: np.ndarray | None,
        intr: CameraIntrinsics | None = None,
    ) -> np.ndarray:
        """Detect hand pinch gestures, place P1/P2 in 3D, and draw live 3D ruler."""
        self._ensure_loaded()
        import mediapipe as mp

        h, w = frame.shape[:2]
        if intr is None:
            intr = default_intrinsics(w, h)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        now_ms = int(time.monotonic() * 1000)
        ts_ms = max(now_ms, self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms

        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        out = frame.copy()

        if result.hand_landmarks and depth_m is not None:
            lms = result.hand_landmarks[0]
            thumb_tip = (lms[4].x * w, lms[4].y * h)
            idx_mcp = (lms[5].x * w, lms[5].y * h)
            idx_tip = (lms[8].x * w, lms[8].y * h)

            pinch_px = float(np.hypot(thumb_tip[0] - idx_tip[0], thumb_tip[1] - idx_tip[1]))
            is_pinched = pinch_px < max(w, h) * 0.045

            hit = cast_finger_ray(idx_mcp, idx_tip, depth_m, intr)
            if hit is not None:
                (u, v), p3d = hit
                cv2.circle(out, (u, v), 6, CYAN, 2)
                if is_pinched and not self._was_pinched:
                    if self.p1 is None or (self.p1 is not None and self.p2 is not None):
                        self.p1 = p3d
                        self.p2 = None
                    else:
                        self.p2 = p3d
            self._was_pinched = is_pinched

        if self.p1 is not None:
            u1, v1 = project_point(self.p1, intr)
            cv2.circle(out, (int(u1), int(v1)), 7, (0, 255, 0), -1)
        if self.p1 is not None and self.p2 is not None:
            u1, v1 = project_point(self.p1, intr)
            u2, v2 = project_point(self.p2, intr)
            cv2.line(out, (int(u1), int(v1)), (int(u2), int(v2)), CYAN, 2, cv2.LINE_AA)
            cv2.circle(out, (int(u2), int(v2)), 7, (0, 255, 0), -1)
            dist_cm = measure_3d_distance_cm(self.p1, self.p2)
            mx, my = int((u1 + u2) * 0.5), int((v1 + v2) * 0.5)
            cv2.putText(
                out,
                f"{dist_cm:.1f} cm",
                (mx + 6, max(my - 6, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                CYAN,
                2,
                cv2.LINE_AA,
            )

        return out

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
