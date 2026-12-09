"""Normal-guided depth refinement for sharp furniture corners and transparent objects."""

import numpy as np
from stim_core.calibration import CameraIntrinsics, default_intrinsics


def normals_from_depth(
    depth_m: np.ndarray,
    intr: CameraIntrinsics | None = None,
) -> np.ndarray:
    """Compute unit surface normals (H, W, 3) from metric depth map via central differences."""
    h, w = depth_m.shape[:2]
    if intr is None:
        intr = default_intrinsics(w, h)

    z = np.maximum(depth_m.astype(np.float64), 0.05)
    dz_du = np.zeros_like(z)
    dz_dv = np.zeros_like(z)
    dz_du[:, 1:-1] = 0.5 * (z[:, 2:] - z[:, :-2])
    dz_dv[1:-1, :] = 0.5 * (z[2:, :] - z[:-2, :])

    # Partial derivatives of P(u, v) = Z * [(u-cx)/fx, (v-cy)/fy, 1]
    u = np.arange(w, dtype=np.float64)[None, :]
    v = np.arange(h, dtype=np.float64)[:, None]
    x_ray = (u - intr.cx) / intr.fx
    y_ray = (v - intr.cy) / intr.fy

    dp_du_x = z / intr.fx + x_ray * dz_du
    dp_du_y = y_ray * dz_du
    dp_du_z = dz_du

    dp_dv_x = x_ray * dz_dv
    dp_dv_y = z / intr.fy + y_ray * dz_dv
    dp_dv_z = dz_dv

    dp_du = np.stack([dp_du_x, dp_du_y, dp_du_z], axis=-1)
    dp_dv = np.stack([dp_dv_x, dp_dv_y, dp_dv_z], axis=-1)

    # Normal pointing toward camera (-Z)
    normals = np.cross(dp_dv, dp_du)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1e-8))
    flip = normals[..., 2] > 0
    normals[flip] *= -1.0
    return normals.astype(np.float32)


def refine_depth_with_normals(
    depth_m: np.ndarray,
    normals: np.ndarray,
    intr: CameraIntrinsics | None = None,
    iters: int = 12,
    data_weight: float = 0.25,
    normal_weight: float = 0.75,
    edge_sharpness: float = 0.2,
) -> np.ndarray:
    """Fuse predicted surface normal field N(u, v) with metric depth Z(u, v).

    Uses vectorized edge-aware Jacobi relaxation so planar surfaces and sharp 90-deg
    furniture corners or transparent objects snap to the normal field while preserving
    overall metric depth scale.
    """
    h, w = depth_m.shape[:2]
    if intr is None:
        intr = default_intrinsics(w, h)

    z0 = np.clip(depth_m.astype(np.float64), 0.05, 50.0)
    n = normals.astype(np.float64)
    n_norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.divide(n, np.maximum(n_norm, 1e-8))
    nz = np.where(np.abs(n[..., 2]) > 0.15, n[..., 2], np.sign(n[..., 2] - 1e-6) * 0.15)

    # Target local depth gradients from tangent plane: nx * dX + ny * dY + nz * dZ = 0
    # dZ/du ≈ -(nx / nz) * (Z / fx), dZ/dv ≈ -(ny / nz) * (Z / fy)
    dz_du_target = -(n[..., 0] / nz) * (z0 / intr.fx)
    dz_dv_target = -(n[..., 1] / nz) * (z0 / intr.fy)

    # Edge-preserving weights: suppress smoothing across sharp normal discontinuities
    dn_x = np.linalg.norm(n[:, 1:] - n[:, :-1], axis=-1)
    dn_y = np.linalg.norm(n[1:, :] - n[:-1, :], axis=-1)
    wx = np.exp(-np.square(dn_x / max(edge_sharpness, 1e-3)))
    wy = np.exp(-np.square(dn_y / max(edge_sharpness, 1e-3)))

    z = z0.copy()
    denom_base = data_weight + normal_weight * 4.0

    for _ in range(max(1, int(iters))):
        rhs = data_weight * z0.copy()
        w_sum = np.full((h, w), data_weight, dtype=np.float64)

        # Left / Right neighbors
        w_r = normal_weight * wx
        rhs[:, :-1] += w_r * (z[:, 1:] - dz_du_target[:, :-1])
        rhs[:, 1:] += w_r * (z[:, :-1] + dz_du_target[:, :-1])
        w_sum[:, :-1] += w_r
        w_sum[:, 1:] += w_r

        # Up / Down neighbors
        w_d = normal_weight * wy
        rhs[:-1, :] += w_d * (z[1:, :] - dz_dv_target[:-1, :])
        rhs[1:, :] += w_d * (z[:-1, :] + dz_dv_target[:-1, :])
        w_sum[:-1, :] += w_d
        w_sum[1:, :] += w_d

        z = np.divide(rhs, np.maximum(w_sum, denom_base * 0.1))

    return np.clip(z, 0.05, 50.0).astype(np.float32)
