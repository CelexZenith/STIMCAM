"""Mirror and glass window depth inpainting via surrounding-wall RANSAC plane fitting."""

import cv2
import numpy as np
from stim_core.calibration import CameraIntrinsics, default_intrinsics
from stim_core.types import Detection

REPAIR_LABELS = frozenset({"mirror", "window", "glass", "glass door", "glass wall"})


def fit_ransac_plane(
    points_3d: np.ndarray,
    dist_thresh: float = 0.025,
    max_iters: int = 120,
    seed: int = 42,
) -> tuple[np.ndarray, float] | None:
    """Fit plane n . P + d = 0 to (N, 3) points via vectorized RANSAC + SVD refinement."""
    n_pts = len(points_3d)
    if n_pts < 12:
        return None

    rng = np.random.default_rng(seed)
    pts = np.asarray(points_3d, dtype=np.float64)
    best_inliers: np.ndarray | None = None
    best_count = 0

    for _ in range(max_iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm_len = float(np.linalg.norm(normal))
        if norm_len < 1e-8:
            continue
        normal /= norm_len
        d = -float(np.dot(normal, p0))

        dists = np.abs(pts @ normal + d)
        inliers = dists <= dist_thresh
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < 6:
        return None

    inlier_pts = pts[best_inliers]
    centroid = inlier_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    normal = vt[-1]
    normal /= max(float(np.linalg.norm(normal)), 1e-9)
    d = -float(np.dot(normal, centroid))
    return normal, d


def _is_repair_label(label: str, labels: frozenset[str]) -> bool:
    lbl = label.strip().lower()
    if lbl in labels:
        return True
    return any(k in lbl for k in ("mirror", "window", "glass"))


def repair_mirror_glass_depth(
    depth_m: np.ndarray,
    detections: list[Detection],
    intr: CameraIntrinsics | None = None,
    ring_px: int = 20,
    dist_thresh: float = 0.025,
    labels: frozenset[str] = REPAIR_LABELS,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace phantom mirror/window depths using ray-plane intersection from surrounding wall."""
    h, w = depth_m.shape[:2]
    if intr is None:
        intr = default_intrinsics(w, h)

    repaired = depth_m.copy()
    repaired_mask = np.zeros((h, w), dtype=np.uint8)
    ksize = max(3, int(ring_px) * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))

    for det in detections:
        if not _is_repair_label(det.label, labels):
            continue
        m_bad = det.mask > 0
        if int(m_bad.sum()) < 16:
            continue

        dilated = cv2.dilate(m_bad.astype(np.uint8), kernel) > 0
        m_ring = dilated & (~m_bad) & (depth_m > 0.05)

        ys_r, xs_r = np.nonzero(m_ring)
        if len(xs_r) < 20:
            continue

        # Subsample ring for ~2-5ms speed
        step = max(1, len(xs_r) // 400)
        xs_s = xs_r[::step].astype(np.float64)
        ys_s = ys_r[::step].astype(np.float64)
        zs_s = depth_m[ys_r[::step], xs_r[::step]].astype(np.float64)
        ring_pts = np.column_stack(
            [
                (xs_s - intr.cx) * zs_s / intr.fx,
                (ys_s - intr.cy) * zs_s / intr.fy,
                zs_s,
            ]
        )

        plane = fit_ransac_plane(ring_pts, dist_thresh=dist_thresh)
        if plane is None:
            continue
        n, d = plane

        ys_b, xs_b = np.nonzero(m_bad)
        rays = np.column_stack(
            [
                (xs_b.astype(np.float64) - intr.cx) / intr.fx,
                (ys_b.astype(np.float64) - intr.cy) / intr.fy,
                np.ones(len(xs_b), dtype=np.float64),
            ]
        )
        denom = rays @ n
        valid = np.abs(denom) > 1e-4
        z_rep = np.zeros(len(xs_b), dtype=np.float64)
        z_rep[valid] = -d / denom[valid]
        valid &= (z_rep >= 0.05) & (z_rep <= 50.0)
        if not np.any(valid):
            continue

        repaired[ys_b[valid], xs_b[valid]] = z_rep[valid].astype(np.float32)
        repaired_mask[ys_b[valid], xs_b[valid]] = 255

    return repaired, repaired_mask
