"""Metric depth estimation, RGB-guided upsampling, 2-point calibration, and 3D projection."""

import os
import threading
import cv2
import numpy as np
import torch
from PIL import Image
from stim_core.config import BaseConfig
from stim_core.profiler import StageProfiler
from stim_core.queues import LatestFrameQueue


def fast_guided_filter(
    guide_bgr: np.ndarray,
    src_depth: np.ndarray,
    radius: int = 8,
    eps: float = 1e-3,
    subsample: int = 4,
) -> np.ndarray:
    """4x subsampled Fast Guided Filter (He & Sun, 2015) in <2 ms on CPU without contrib."""
    h, w = guide_bgr.shape[:2]
    i_full = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    h_s, w_s = max(16, h // subsample), max(16, w // subsample)

    i_sub = cv2.resize(i_full, (w_s, h_s), interpolation=cv2.INTER_AREA)
    p_sub = cv2.resize(src_depth.astype(np.float32), (w_s, h_s), interpolation=cv2.INTER_AREA)

    r_s = max(1, radius // subsample)
    ksize = (2 * r_s + 1, 2 * r_s + 1)

    mean_i = cv2.boxFilter(i_sub, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p_sub, cv2.CV_32F, ksize)
    corr_i = cv2.boxFilter(i_sub * i_sub, cv2.CV_32F, ksize)
    corr_ip = cv2.boxFilter(i_sub * p_sub, cv2.CV_32F, ksize)

    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)

    a_full = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
    b_full = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)
    return (a_full * i_full + b_full).astype(np.float32)


def guided_upsample_depth(
    rgb_bgr: np.ndarray,
    depth_lowres: np.ndarray,
    radius: int = 8,
    eps: float = 1e-3,
    subsample: int = 4,
) -> np.ndarray:
    """Upsample low-res depth to full RGB size using 4x subsampled fast guided filter."""
    return fast_guided_filter(
        rgb_bgr, depth_lowres, radius=radius, eps=eps, subsample=subsample
    )


def fit_affine_scale(
    z_pred: np.ndarray | list[float],
    z_true: np.ndarray | list[float],
) -> tuple[float, float]:
    """Fit Z_cal = alpha * Z_pred + beta via least squares."""
    zp = np.asarray(z_pred, dtype=np.float64)
    zt = np.asarray(z_true, dtype=np.float64)
    if len(zp) < 2 or np.ptp(zp) < 1e-6:
        return 1.0, 0.0
    a = np.column_stack([zp, np.ones_like(zp)])
    alpha, beta = np.linalg.lstsq(a, zt, rcond=None)[0]
    return float(alpha), float(beta)


def estimate_distance_m(
    mask: np.ndarray,
    depth_m: np.ndarray | None,
) -> float | None:
    """Return median metric distance in meters inside mask."""
    if depth_m is None:
        return None
    m = mask > 0
    if not np.any(m):
        return None
    vals = depth_m[m]
    valid = vals[vals > 0.05]
    if len(valid) == 0:
        return None
    return float(np.median(valid))


class MetricDepthEstimator:
    """Lazy-loaded Depth Anything V2 Metric estimator (PyTorch or OpenVINO)."""

    def __init__(self, cfg: BaseConfig, alpha: float = 1.0, beta: float = 0.0) -> None:
        self.cfg = cfg
        self.alpha = alpha
        self.beta = beta
        self.device = (
            "cpu"
            if cfg.backend == "openvino" or not torch.cuda.is_available()
            else "cuda:0"
        )
        self._processor = None
        self._model = None
        self._is_openvino = False

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoImageProcessor

        ov_dir = os.path.join(self.cfg.openvino_dir, "ov_depth_metric_small")
        if self.cfg.backend == "openvino" and os.path.isdir(ov_dir):
            from optimum.intel import OVModelForDepthEstimation

            self._processor = AutoImageProcessor.from_pretrained(ov_dir)
            ov_dev = "GPU" if self.cfg.device == "xpu" else "CPU"
            self._model = OVModelForDepthEstimation.from_pretrained(ov_dir, device=ov_dev)
            self._is_openvino = True
            return

        from transformers import AutoModelForDepthEstimation

        self._processor = AutoImageProcessor.from_pretrained(self.cfg.depth_model)
        self._model = AutoModelForDepthEstimation.from_pretrained(self.cfg.depth_model)
        self._model.to(self.device)
        self._model.eval()

    def estimate(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Estimate calibrated metric depth in meters (H x W float32) with guided upsampling."""
        self._ensure_loaded()
        h, w = frame_bgr.shape[:2]

        # Downscale long edge for speed, then edge-guided upsample back to (h, w)
        long_edge = self.cfg.depth_long_edge
        scale = min(1.0, long_edge / float(max(h, w)))
        if scale < 1.0:
            small = cv2.resize(
                frame_bgr,
                (max(32, int(w * scale)), max(32, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = frame_bgr

        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        inputs = self._processor(images=image, return_tensors="pt")
        if not self._is_openvino:
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)
            predicted = outputs.predicted_depth

        depth_low = predicted.squeeze().cpu().numpy().astype(np.float32)
        depth_full = guided_upsample_depth(frame_bgr, depth_low)
        calibrated = self.alpha * depth_full + self.beta
        return np.clip(calibrated, 0.05, 50.0).astype(np.float32)


class AsyncDepth:
    """Runs MetricDepthEstimator in a background thread via LatestFrameQueue."""

    def __init__(
        self,
        cfg: BaseConfig,
        smooth: float = 0.7,
        profiler: StageProfiler | None = None,
        alpha: float = 1.0,
        beta: float = 0.0,
    ) -> None:
        self._estimator = MetricDepthEstimator(cfg, alpha=alpha, beta=beta)
        self._smooth = smooth
        self._profiler = profiler
        self._out_lock = threading.Lock()
        self._queue: LatestFrameQueue[np.ndarray] = LatestFrameQueue()
        self._latest: np.ndarray | None = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @property
    def dropped_count(self) -> int:
        return self._queue.dropped_count

    def set_affine(self, alpha: float, beta: float) -> None:
        self._estimator.alpha = alpha
        self._estimator.beta = beta

    def _loop(self) -> None:
        while self._running:
            frame = self._queue.pop(timeout=0.02)
            if frame is None:
                continue
            if self._profiler is not None:
                with self._profiler.track("depth"):
                    current = self._estimator.estimate(frame)
            else:
                current = self._estimator.estimate(frame)
            with self._out_lock:
                if self._latest is not None and self._latest.shape == current.shape:
                    self._latest = (
                        self._smooth * self._latest + (1.0 - self._smooth) * current
                    ).astype(np.float32)
                else:
                    self._latest = current

    def submit(self, frame: np.ndarray) -> None:
        """Queue the latest frame for background metric depth estimation."""
        self._queue.push(frame)

    def latest(self) -> np.ndarray | None:
        """Return the latest temporally smoothed metric depth map (meters)."""
        with self._out_lock:
            return None if self._latest is None else self._latest.copy()

    def estimate_sync(self, frame: np.ndarray) -> np.ndarray:
        """Run synchronous metric depth estimation (for snapshot or export)."""
        if self._profiler is not None:
            with self._profiler.track("depth"):
                d = self._estimator.estimate(frame)
        else:
            d = self._estimator.estimate(frame)
        with self._out_lock:
            self._latest = d
        return d

    def close(self) -> None:
        """Stop the background depth thread."""
        self._running = False
        self._thread.join(timeout=2.0)


def depth_to_nearness(depth_m: np.ndarray) -> np.ndarray:
    """Convert metric depth (meters, smaller=nearer) to normalized nearness (larger=nearer)."""
    d_min, d_max = float(depth_m.min()), float(depth_m.max())
    if d_max - d_min < 1e-6:
        return np.full_like(depth_m, 0.5, dtype=np.float32)
    return (1.0 - (depth_m - d_min) / (d_max - d_min)).astype(np.float32)


def lift_mesh_to_3d(
    triangles: list[np.ndarray],
    depth_m: np.ndarray,
    focal_length: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift 2D pixel triangles into 3D camera coordinates (meters)."""
    if not triangles:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)

    h, w = depth_m.shape[:2]
    f = float(focal_length if focal_length is not None else max(w, h))
    cx, cy = w * 0.5, h * 0.5

    vert_index: dict[tuple[int, int], int] = {}
    verts_3d: list[list[float]] = []
    tri_indices: list[list[int]] = []

    for tri in triangles:
        idx_row: list[int] = []
        for px, py in tri:
            u = int(np.clip(px, 0, w - 1))
            v = int(np.clip(py, 0, h - 1))
            key = (u, v)
            if key not in vert_index:
                vert_index[key] = len(verts_3d)
                z = float(depth_m[v, u])
                x = (u - cx) * z / f
                y = (v - cy) * z / f
                verts_3d.append([x, y, z])
            idx_row.append(vert_index[key])
        tri_indices.append(idx_row)

    return np.asarray(verts_3d, dtype=np.float32), np.asarray(tri_indices, dtype=np.int32)


def project_3d_to_2d(
    points_3d: np.ndarray,
    width: int,
    height: int,
    yaw: float = 0.0,
    pitch: float = 0.0,
    zoom: float = 1.0,
    center_3d: np.ndarray | None = None,
    focal_length: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate 3D points around center_3d and project onto a 2D viewport."""
    if len(points_3d) == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)

    center = (
        center_3d
        if center_3d is not None
        else np.array([0.0, 0.0, 1.8], dtype=np.float32)
    )
    p = points_3d - center

    cy, sy = np.cos(yaw), np.sin(yaw)
    x1 = p[:, 0] * cy + p[:, 2] * sy
    z1 = -p[:, 0] * sy + p[:, 2] * cy
    y1 = p[:, 1]

    cp, sp = np.cos(pitch), np.sin(pitch)
    y2 = y1 * cp - z1 * sp
    z2 = y1 * sp + z1 * cp
    x2 = x1

    cam_pts = np.column_stack([x2, y2, z2]) + center
    z = cam_pts[:, 2]
    safe_z = np.where(z > 0.1, z, 0.1)

    f = float(focal_length if focal_length is not None else max(width, height)) * zoom
    u = cam_pts[:, 0] * f / safe_z + width * 0.5
    v = cam_pts[:, 1] * f / safe_z + height * 0.5
    return np.column_stack([u, v]).astype(np.float32), z.astype(np.float32)
