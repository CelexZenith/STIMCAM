"""Markerless metric self-calibration via human face IPD and A4/desk object anchors."""

from collections import deque
import threading
import cv2
import numpy as np
from stim_core.calibration import CameraIntrinsics
from stim_core.depth import estimate_distance_m
from stim_core.types import Detection

ADULT_IPD_M = 0.063
A4_WIDTH_M = 0.210
A4_HEIGHT_M = 0.297
A4_ASPECT = A4_HEIGHT_M / A4_WIDTH_M  # ~1.4142


def estimate_ipd_distance_m(
    left_iris_xy: tuple[float, float],
    right_iris_xy: tuple[float, float],
    fx: float,
    ipd_m: float = ADULT_IPD_M,
) -> float | None:
    """Estimate true camera-to-face distance (meters) from iris pixel separation."""
    dx = float(right_iris_xy[0]) - float(left_iris_xy[0])
    dy = float(right_iris_xy[1]) - float(left_iris_xy[1])
    d_px = float(np.hypot(dx, dy))
    if d_px < 4.0 or fx <= 1.0:
        return None
    z_true = (float(fx) * float(ipd_m)) / d_px
    if not (0.15 <= z_true <= 6.0):
        return None
    return z_true


def estimate_a4_distance_m(
    mask: np.ndarray,
    fx: float,
    aspect_tol: float = 0.25,
) -> float | None:
    """Estimate distance to a detected A4 sheet from its oriented bounding rect."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 60:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float32)
    (_cx, _cy), (rw, rh), _ang = cv2.minAreaRect(pts)
    short_px = min(rw, rh)
    long_px = max(rw, rh)
    if short_px < 15.0 or fx <= 1.0:
        return None
    ratio = long_px / short_px
    if abs(ratio - A4_ASPECT) > aspect_tol:
        return None
    z_w = (float(fx) * A4_WIDTH_M) / short_px
    z_h = (float(fx) * A4_HEIGHT_M) / long_px
    z_true = 0.5 * (z_w + z_h)
    if not (0.15 <= z_true <= 5.0):
        return None
    return z_true


def estimate_known_object_distance_m(
    mask: np.ndarray,
    fx: float,
    known_width_m: float,
) -> float | None:
    """Estimate true distance from a mask whose horizontal span is known_width_m."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 25 or fx <= 1.0 or known_width_m <= 0.0:
        return None
    px_w = float(xs.max() - xs.min() + 1)
    if px_w < 8.0:
        return None
    z_true = (float(fx) * float(known_width_m)) / px_w
    if not (0.15 <= z_true <= 10.0):
        return None
    return z_true


class AutoScaleCalibrator:
    """Maintains a running median metric scale factor alpha = Z_true / Z_pred."""

    def __init__(
        self,
        window_size: int = 31,
        known_widths_m: dict[str, float] | None = None,
    ) -> None:
        self._ratios: deque[float] = deque(maxlen=window_size)
        self._lock = threading.Lock()
        self.known_widths_m = {
            k.lower(): float(v) for k, v in (known_widths_m or {}).items()
        }
        self._alpha: float = 1.0
        self.is_locked: bool = False

    @property
    def alpha(self) -> float:
        with self._lock:
            return self._alpha

    @property
    def sample_count(self) -> int:
        with self._lock:
            return len(self._ratios)

    def _record_ratio(self, z_true: float, z_pred: float) -> float | None:
        if z_pred <= 0.05 or z_true <= 0.05:
            return None
        ratio = z_true / z_pred
        if not (0.25 <= ratio <= 4.0):
            return None
        with self._lock:
            self._ratios.append(float(ratio))
            self._alpha = float(np.median(self._ratios))
            return self._alpha

    def update_from_face_iris(
        self,
        left_iris_xy: tuple[float, float],
        right_iris_xy: tuple[float, float],
        depth_m: np.ndarray,
        intr: CameraIntrinsics,
    ) -> float | None:
        """Update running scale from a frontal face's left/right iris centers."""
        z_true = estimate_ipd_distance_m(left_iris_xy, right_iris_xy, intr.fx)
        if z_true is None:
            return None
        mx = int(np.clip(0.5 * (left_iris_xy[0] + right_iris_xy[0]), 0, depth_m.shape[1] - 1))
        my = int(np.clip(0.5 * (left_iris_xy[1] + right_iris_xy[1]), 0, depth_m.shape[0] - 1))
        y0, y1 = max(0, my - 6), min(depth_m.shape[0], my + 7)
        x0, x1 = max(0, mx - 6), min(depth_m.shape[1], mx + 7)
        patch = depth_m[y0:y1, x0:x1]
        valid = patch[patch > 0.05]
        if len(valid) == 0:
            return None
        z_pred = float(np.median(valid))
        return self._record_ratio(z_true, z_pred)

    def update_from_face_iris_guarded(
        self,
        left_iris_px: np.ndarray | tuple[float, float],
        right_iris_px: np.ndarray | tuple[float, float],
        z_pred_face: float,
        fx: float,
        face_yaw_deg: float = 0.0,
    ) -> tuple[float, bool]:
        """Update running metric scale alpha with yaw guard and 3% MAD auto-lock."""
        with self._lock:
            if self.is_locked or abs(face_yaw_deg) > 15.0 or z_pred_face <= 0.15:
                return self._alpha, self.is_locked

        l_pt = np.asarray(left_iris_px, dtype=np.float64)
        r_pt = np.asarray(right_iris_px, dtype=np.float64)
        ipd_px = float(np.linalg.norm(r_pt - l_pt))
        if ipd_px < 12.0 or fx <= 1.0:
            return self.alpha, self.is_locked

        z_true = (float(fx) * ADULT_IPD_M) / ipd_px
        sample_alpha = z_true / float(z_pred_face)
        with self._lock:
            if 0.3 <= sample_alpha <= 3.0:
                self._ratios.append(sample_alpha)
            if len(self._ratios) >= 15:
                arr = np.array(list(self._ratios)[-30:], dtype=np.float64)
                med = float(np.median(arr))
                mad = float(np.median(np.abs(arr - med)))
                rel_err = (1.4826 * mad) / (med + 1e-8)
                self._alpha = med
                if rel_err < 0.03:
                    self.is_locked = True
            return self._alpha, self.is_locked

    def update_from_detections(
        self,
        detections: list[Detection],
        depth_m: np.ndarray,
        intr: CameraIntrinsics,
    ) -> float | None:
        """Scan detections for A4 paper or saved desk reference objects to update scale."""
        updated: float | None = None
        for det in detections:
            lbl = det.label.strip().lower()
            z_true: float | None = None
            if any(k in lbl for k in ("a4", "paper", "sheet")):
                z_true = estimate_a4_distance_m(det.mask, intr.fx)
            elif lbl in self.known_widths_m:
                z_true = estimate_known_object_distance_m(
                    det.mask, intr.fx, self.known_widths_m[lbl]
                )
            if z_true is None:
                continue
            z_pred = estimate_distance_m(det.mask, depth_m)
            if z_pred is not None:
                res = self._record_ratio(z_true, z_pred)
                if res is not None:
                    updated = res
        return updated
