"""Purple depth-warped wireframe grid and animated scan bar (Mode A)."""

import time
import cv2
import numpy as np

PURPLE = (255, 130, 175)
BAR_HIGHLIGHT = (255, 220, 240)


def scan(
    frame: np.ndarray,
    mask: np.ndarray,
    nearness: np.ndarray,
    spacing: int = 16,
    bend: int = 60,
    now: float | None = None,
) -> np.ndarray:
    """Draw a glowing purple depth-warped grid and scan bar clipped to mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return frame

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1

    m = mask[y0:y1, x0:x1].astype(bool)
    d_roi = nearness[y0:y1, x0:x1]
    lo, hi = float(d_roi[m].min()), float(d_roi[m].max())
    d = cv2.GaussianBlur((d_roi - lo) / (hi - lo + 1e-6), (9, 9), 0)

    gy, gx = np.ogrid[y0:y1, x0:x1]
    grid = ((gx + bend * d) % spacing < 1.3) | ((gy + bend * d) % spacing < 1.3)

    t = time.time() if now is None else now
    span = max(x1 - x0 - 1, 1)
    bar = x0 + ((t * 0.4) % 1.0) * span

    roi_frame = frame[y0:y1, x0:x1]
    lines = np.zeros_like(roi_frame)
    lines[m & grid & (gx < bar)] = PURPLE

    out_roi = cv2.add(roi_frame, cv2.GaussianBlur(lines, (0, 0), 3))
    out_roi[lines.any(axis=2)] = PURPLE
    out_roi[m & (np.abs(gx - bar) < 2)] = BAR_HIGHLIGHT

    out = frame.copy()
    out[y0:y1, x0:x1] = out_roi
    return out


def scan_all(
    frame: np.ndarray,
    masks: list[np.ndarray],
    nearness: np.ndarray | None,
    spacing: int = 16,
    bend: int = 60,
    now: float | None = None,
) -> np.ndarray:
    """Apply the purple live-wrap scanner across all detected object masks."""
    if not masks or nearness is None:
        return frame
    out = frame
    for m in masks:
        out = scan(out, m, nearness, spacing=spacing, bend=bend, now=now)
    return out


def mask_flying_pixels(depth: np.ndarray, grad_thresh: float = 0.08) -> np.ndarray:
    """Zero out silhouette/discontinuity pixels where depth jumps sharply."""
    d = depth.astype(np.float32)
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    clean = d.copy()
    clean[grad_mag > grad_thresh] = 0.0
    return clean


def align_monocular_depth_affine(
    z_pred: np.ndarray,
    z_ref: np.ndarray,
    min_overlap: int = 500,
    max_residual_m: float = 0.035,
) -> tuple[np.ndarray, float, bool]:
    """Solve Z_aligned = a * Z_pred + b via 3-iteration Huber IRLS."""
    valid = (z_pred > 0.2) & (z_pred < 6.0) & (z_ref > 0.2) & (z_ref < 6.0)
    if int(valid.sum()) < min_overlap:
        return z_pred, 999.0, False

    x = z_pred[valid].astype(np.float64)
    y = z_ref[valid].astype(np.float64)

    w = np.ones_like(x)
    a, b = 1.0, 0.0
    for _ in range(3):
        mat_a = np.column_stack([x, np.ones_like(x)])
        aw = mat_a * w[:, None]
        yw = y * w
        params, _, _, _ = np.linalg.lstsq(aw, yw, rcond=None)
        a, b = float(params[0]), float(params[1])
        res = np.abs((a * x + b) - y)
        delta = max(0.02, float(np.median(res)) * 1.5)
        w = np.where(res <= delta, 1.0, delta / (res + 1e-8))

    if not (0.5 <= a <= 1.8):
        return z_pred, 999.0, False

    med_res = float(np.median(np.abs((a * x + b) - y)))
    z_aligned = np.where(z_pred > 0.0, a * z_pred + b, 0.0).astype(np.float32)
    return z_aligned, med_res, (med_res <= max_residual_m)


def track_rgbd_with_gyro_prior(
    prev_rgbd,
    curr_rgbd,
    intrinsic,
    R_curr_prev_gyro: np.ndarray,
) -> tuple[bool, np.ndarray]:
    """Run Open3D Hybrid RGB-D odometry initialized with IMU gyro rotation."""
    import open3d as o3d

    odo_init = np.eye(4, dtype=np.float64)
    odo_init[:3, :3] = R_curr_prev_gyro

    option = o3d.pipelines.odometry.OdometryOption(
        depth_diff_max=0.05,
        depth_min=0.2,
        depth_max=5.0,
    )
    success, trans, _info = o3d.pipelines.odometry.compute_rgbd_odometry(
        curr_rgbd,
        prev_rgbd,
        intrinsic,
        odo_init,
        o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm(),
        option,
    )
    return bool(success), trans
