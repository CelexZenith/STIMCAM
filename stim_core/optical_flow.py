"""Sparse Lucas-Kanade optical flow keyframe interpolation."""

import cv2
import numpy as np
from stim_core.types import Detection


class OpticalFlowTracker:
    """Propagates detection masks/boxes across intermediate frames between YOLOE keyframes."""

    def __init__(self) -> None:
        self._prev_gray: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None
        self._prev_dets: list[Detection] = []
        self._det_indices: list[int] = []

    def reset_keyframe(self, frame_bgr: np.ndarray, detections: list[Detection]) -> None:
        """Anchor sparse feature points inside each detection mask on a YOLOE keyframe."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        self._prev_gray = gray
        self._prev_dets = detections
        pts_list: list[np.ndarray] = []
        idx_list: list[int] = []

        for det_i, det in enumerate(detections):
            ys, xs = np.nonzero(det.mask)
            if len(xs) == 0:
                continue
            cx = float(xs.mean())
            cy = float(ys.mean())
            pts_list.append([[cx, cy]])
            idx_list.append(det_i)

        if pts_list:
            self._prev_pts = np.asarray(pts_list, dtype=np.float32)
            self._det_indices = idx_list
        else:
            self._prev_pts = None
            self._det_indices = []

    def step(self, frame_bgr: np.ndarray) -> tuple[list[Detection], float]:
        """Track anchor points via PyrLK and shift masks; returns (detections, mean_flow)."""
        if self._prev_gray is None or self._prev_pts is None or not self._prev_dets:
            return self._prev_dets, 0.0

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, self._prev_pts, None
        )
        if next_pts is None or status is None:
            return self._prev_dets, 0.0

        h, w = frame_bgr.shape[:2]
        shifts: dict[int, tuple[float, float]] = {}
        flows: list[float] = []

        for k, det_i in enumerate(self._det_indices):
            if status[k, 0] == 1:
                dx = float(next_pts[k, 0, 0] - self._prev_pts[k, 0, 0])
                dy = float(next_pts[k, 0, 1] - self._prev_pts[k, 0, 1])
                shifts[det_i] = (dx, dy)
                flows.append(float(np.hypot(dx, dy)))

        updated: list[Detection] = []
        for det_i, det in enumerate(self._prev_dets):
            dx, dy = shifts.get(det_i, (0.0, 0.0))
            if abs(dx) >= 0.5 or abs(dy) >= 0.5:
                mat = np.float32([[1, 0, dx], [0, 1, dy]])
                shifted_mask = cv2.warpAffine(
                    det.mask, mat, (w, h), flags=cv2.INTER_NEAREST
                )
                updated.append(Detection(det.track_id, det.label, det.confidence, shifted_mask))
            else:
                updated.append(det)

        self._prev_gray = gray
        self._prev_pts = next_pts
        self._prev_dets = updated
        mean_flow = float(np.mean(flows)) if flows else 0.0
        return updated, mean_flow
