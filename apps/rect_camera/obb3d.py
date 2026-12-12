"""Plane-aligned 3D Oriented Bounding Box (OBB) fitting and projection."""

from dataclasses import dataclass
import cv2
import numpy as np
from stim_core.calibration import CameraIntrinsics, backproject_mask
from stim_core.types import OBB3D


@dataclass
class RoomFrame:
    """Manhattan-World orthonormal room basis (nx, ny=floor, nz=wall)."""

    nx: np.ndarray  # (3,)
    ny: np.ndarray  # (3,) floor normal
    nz: np.ndarray  # (3,) wall normal
    floor_offset: float = 0.0  # plane equation ny . x + d = 0 -> height = ny . p + d


def _corners_from_basis(center: np.ndarray, axes: np.ndarray, half_extents: np.ndarray) -> np.ndarray:
    """Build 8 corners (8, 3) from center, 3x3 orthonormal axes columns, and half_extents."""
    signs = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        dtype=np.float64,
    )
    offsets = signs * half_extents[None, :]
    return center[None, :] + offsets @ axes.T


def fit_obb_from_points(
    points_3d: np.ndarray,
    plane_normal: np.ndarray | None = None,
    use_outlier_filter: bool = True,
) -> OBB3D | None:
    """Fit a 3D OBB (optionally plane-aligned) to (N, 3) points in meters."""
    if len(points_3d) < 12:
        return None

    pts = points_3d
    if use_outlier_filter and len(pts) >= 30:
        import open3d as o3d

        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        pcd_clean, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        if len(pcd_clean.points) >= 12:
            pts = np.asarray(pcd_clean.points)

    if plane_normal is not None:
        n = plane_normal / max(float(np.linalg.norm(plane_normal)), 1e-9)
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u_axis = np.cross(n, ref)
        u_axis /= np.linalg.norm(u_axis)
        v_axis = np.cross(n, u_axis)

        proj_u = pts @ u_axis
        proj_v = pts @ v_axis
        proj_n = pts @ n

        uv_2d = np.column_stack([proj_u, proj_v]).astype(np.float32)
        rect = cv2.minAreaRect(uv_2d)
        (cu, cv_c), (rw, rh), angle_deg = rect
        rad = np.deg2rad(angle_deg)
        c_ang, s_ang = np.cos(rad), np.sin(rad)

        axis0 = c_ang * u_axis + s_ang * v_axis
        axis1 = -s_ang * u_axis + c_ang * v_axis
        axis2 = n

        n_min, n_max = float(proj_n.min()), float(proj_n.max())
        depth_h = max(n_max - n_min, 1e-3)
        center = cu * u_axis + cv_c * v_axis + 0.5 * (n_min + n_max) * n
        axes = np.column_stack([axis0, axis1, axis2])
        half_ext = np.array([max(rw, 1e-3) * 0.5, max(rh, 1e-3) * 0.5, depth_h * 0.5])
        corners = _corners_from_basis(center, axes, half_ext)
        extents_cm = (
            float(max(rw, 1e-3) * 100.0),
            float(max(rh, 1e-3) * 100.0),
            float(depth_h * 100.0),
        )
    else:
        import open3d as o3d

        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        obb = pcd.get_oriented_bounding_box()
        corners = np.asarray(obb.get_box_points())
        # Order corners into standard prism topology using obb center/R/extent
        half_ext = np.asarray(obb.extent) * 0.5
        corners = _corners_from_basis(np.asarray(obb.center), np.asarray(obb.R), half_ext)
        center = np.asarray(obb.center)
        ext = np.asarray(obb.extent) * 100.0
        extents_cm = (float(ext[0]), float(ext[1]), float(ext[2]))

    dist_m = float(np.linalg.norm(center))
    return OBB3D(
        corners_3d=corners,
        extents_cm=extents_cm,
        center_3d=center,
        distance_m=dist_m,
    )


def fit_manhattan_frame(depth_m: np.ndarray, intr: CameraIntrinsics, step: int = 8) -> RoomFrame | None:
    """Fit dominant floor normal ny and orthogonal wall normal nz via RANSAC."""
    import open3d as o3d

    mask = np.ones(depth_m.shape[:2], dtype=np.uint8)
    pts = backproject_mask(mask, depth_m, intr, step=step)
    if len(pts) < 60:
        return None

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    model1, inliers1 = pcd.segment_plane(distance_threshold=0.015, ransac_n=3, num_iterations=200)
    ny = np.asarray(model1[:3], dtype=np.float64)
    ny_norm = float(np.linalg.norm(ny))
    if ny_norm < 1e-6:
        return None
    ny /= ny_norm
    d_floor = float(model1[3]) / ny_norm
    # Orient ny upward (negative camera Y)
    if ny[1] > 0:
        ny = -ny
        d_floor = -d_floor

    # Try second orthogonal plane (wall) from remaining points
    rest = pcd.select_by_index(inliers1, invert=True)
    nz = None
    if len(rest.points) >= 50:
        model2, _ = rest.segment_plane(distance_threshold=0.02, ransac_n=3, num_iterations=150)
        cand = np.asarray(model2[:3], dtype=np.float64)
        cand_norm = float(np.linalg.norm(cand))
        if cand_norm > 1e-6:
            cand /= cand_norm
            # Orthogonalize against ny
            cand = cand - np.dot(cand, ny) * ny
            if float(np.linalg.norm(cand)) > 0.2:
                nz = cand / np.linalg.norm(cand)

    if nz is None:
        ref = np.array([0.0, 0.0, 1.0]) if abs(ny[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        nz = ref - np.dot(ref, ny) * ny
        nz /= np.linalg.norm(nz)

    nx = np.cross(ny, nz)
    nx /= max(float(np.linalg.norm(nx)), 1e-9)
    return RoomFrame(nx=nx, ny=ny, nz=nz, floor_offset=d_floor)


def gravity_rotation_matrix(g_cam: np.ndarray) -> np.ndarray:
    """Return R_world_cam (3x3) aligning camera-frame gravity g_cam with world -Y [0, -1, 0]."""
    g = np.asarray(g_cam, dtype=np.float64)
    g = g / (float(np.linalg.norm(g)) + 1e-8)
    target = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    v = np.cross(g, target)
    c = float(np.dot(g, target))
    if float(np.linalg.norm(v)) < 1e-6:
        return np.eye(3, dtype=np.float64) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * (1.0 / (1.0 + c))


def estimate_floor_y_1d(pts_world: np.ndarray, bin_size_m: float = 0.02) -> float:
    """1D histogram mode on the lowest 25% of scene points to find floor height."""
    y = pts_world[:, 1]
    cutoff = np.percentile(y, 25.0)
    low_y = y[y <= cutoff]
    if len(low_y) < 30:
        return float(np.min(y))
    y_min, y_max = float(low_y.min()), float(low_y.max())
    if (y_max - y_min) < bin_size_m:
        return float(np.median(low_y))
    bins = max(4, int((y_max - y_min) / bin_size_m))
    hist, edges = np.histogram(low_y, bins=bins)
    peak_idx = int(np.argmax(hist))
    return float(0.5 * (edges[peak_idx] + edges[peak_idx + 1]))


def fit_gravity_aligned_obb(
    pts_cam: np.ndarray,
    g_cam: np.ndarray,
    quantile_trim: float = 0.05,
) -> OBB3D | None:
    """Fit a gravity-aligned 3D OBB in <0.5 ms using 2D minAreaRect on the XZ ground plane."""
    if len(pts_cam) < 12:
        return None
    R_w_c = gravity_rotation_matrix(g_cam)
    pts_w = (R_w_c @ pts_cam.T).T

    y_min = float(np.quantile(pts_w[:, 1], quantile_trim))
    y_max = float(np.quantile(pts_w[:, 1], 1.0 - quantile_trim))
    height = max(0.01, y_max - y_min)
    y_center = 0.5 * (y_min + y_max)

    xz = pts_w[:, [0, 2]].astype(np.float32)
    med_xz = np.median(xz, axis=0)
    dists = np.linalg.norm(xz - med_xz, axis=1)
    xz_inliers = xz[dists <= np.quantile(dists, 1.0 - quantile_trim)]
    if len(xz_inliers) < 5:
        xz_inliers = xz

    (cx, cz), (w, d), angle_deg = cv2.minAreaRect(xz_inliers)
    theta = np.deg2rad(angle_deg)
    cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))

    R_obb_w = np.array(
        [
            [cos_t, 0.0, -sin_t],
            [0.0, 1.0, 0.0],
            [sin_t, 0.0, cos_t],
        ],
        dtype=np.float64,
    )
    center_w = np.array([cx, y_center, cz], dtype=np.float64)
    center_cam = R_w_c.T @ center_w
    R_obb_cam = R_w_c.T @ R_obb_w
    w_m = max(0.01, float(w))
    d_m = max(0.01, float(d))
    half_ext = np.array([w_m * 0.5, height * 0.5, d_m * 0.5], dtype=np.float64)
    corners = _corners_from_basis(center_cam, R_obb_cam, half_ext)
    return OBB3D(
        corners_3d=corners,
        extents_cm=(w_m * 100.0, height * 100.0, d_m * 100.0),
        center_3d=center_cam,
        distance_m=float(np.linalg.norm(center_cam)),
    )


def fit_dominant_plane(depth_m: np.ndarray, intr: CameraIntrinsics, step: int = 8) -> np.ndarray | None:
    """Fit dominant support plane normal via Open3D RANSAC on background depth."""
    rf = fit_manhattan_frame(depth_m, intr, step=step)
    return rf.ny if rf is not None else None


def fit_object_obb(
    mask: np.ndarray,
    depth_m: np.ndarray,
    intr: CameraIntrinsics,
    plane_normal: np.ndarray | None = None,
    step: int = 3,
    g_cam: np.ndarray | None = None,
) -> OBB3D | None:
    """Back-project object mask + metric depth and fit a 3D OBB."""
    pts = backproject_mask(mask, depth_m, intr, step=step)
    if g_cam is not None:
        return fit_gravity_aligned_obb(pts, g_cam)
    return fit_obb_from_points(pts, plane_normal=plane_normal, use_outlier_filter=True)
