"""Camera intrinsics, ChArUco calibration helpers, undistortion, and pinhole 3D projection."""

from dataclasses import dataclass
import json
import os
import cv2
import numpy as np


@dataclass
class CameraIntrinsics:
    """Pinhole camera matrix, distortion coefficients, and 2-point metric depth affine fit."""

    K: np.ndarray  # (3, 3) float64
    dist_coeffs: np.ndarray  # (5,) float64
    width: int
    height: int
    affine_alpha: float = 1.0
    affine_beta: float = 0.0

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])

    @property
    def cx(self) -> float:
        return float(self.K[0, 2])

    @property
    def cy(self) -> float:
        return float(self.K[1, 2])


def default_intrinsics(width: int = 640, height: int = 480) -> CameraIntrinsics:
    """Return uncalibrated pinhole fallback intrinsics for width x height."""
    f = float(max(width, height))
    k = np.array(
        [[f, 0.0, width * 0.5], [0.0, f, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return CameraIntrinsics(
        K=k,
        dist_coeffs=np.zeros(5, dtype=np.float64),
        width=width,
        height=height,
    )


def save_intrinsics(intr: CameraIntrinsics, path: str = "camera_intrinsics.json") -> None:
    """Persist CameraIntrinsics to JSON."""
    payload = {
        "K": intr.K.tolist(),
        "dist_coeffs": intr.dist_coeffs.tolist(),
        "width": int(intr.width),
        "height": int(intr.height),
        "affine_alpha": float(intr.affine_alpha),
        "affine_beta": float(intr.affine_beta),
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_intrinsics(
    path: str = "camera_intrinsics.json",
    width: int = 640,
    height: int = 480,
) -> CameraIntrinsics:
    """Load CameraIntrinsics from JSON, or return default_intrinsics if missing."""
    if not os.path.exists(path):
        return default_intrinsics(width, height)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    k = np.asarray(data["K"], dtype=np.float64)
    d = np.asarray(data["dist_coeffs"], dtype=np.float64)
    saved_w = int(data.get("width", width))
    saved_h = int(data.get("height", height))
    if (saved_w, saved_h) != (width, height) and saved_w > 0 and saved_h > 0:
        sx = width / float(saved_w)
        sy = height / float(saved_h)
        k[0, 0] *= sx
        k[0, 2] *= sx
        k[1, 1] *= sy
        k[1, 2] *= sy
    return CameraIntrinsics(
        K=k,
        dist_coeffs=d,
        width=width,
        height=height,
        affine_alpha=float(data.get("affine_alpha", 1.0)),
        affine_beta=float(data.get("affine_beta", 0.0)),
    )


def build_undistort_maps(intr: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray]:
    """Precompute cv2.remap LUTs for fast full-frame undistortion."""
    return cv2.initUndistortRectifyMap(
        intr.K,
        intr.dist_coeffs,
        None,
        intr.K,
        (intr.width, intr.height),
        cv2.CV_16SC2,
    )


def undistort_pixel(u_raw: float, v_raw: float, intr: CameraIntrinsics) -> tuple[float, float]:
    """Undistort a raw pixel coordinate (u_raw, v_raw) using K and dist_coeffs."""
    if not np.any(intr.dist_coeffs):
        return float(u_raw), float(v_raw)
    pts = np.array([[[u_raw, v_raw]]], dtype=np.float64)
    und = cv2.undistortPoints(pts, intr.K, intr.dist_coeffs, P=intr.K)
    return float(und[0, 0, 0]), float(und[0, 0, 1])


def backproject_pixel(
    u: float,
    v: float,
    z_m: float,
    intr: CameraIntrinsics,
) -> np.ndarray:
    """Back-project rectified pixel (u, v) and metric depth z_m to 3D (X, Y, Z) in meters."""
    x = (u - intr.cx) * z_m / intr.fx
    y = (v - intr.cy) * z_m / intr.fy
    return np.array([x, y, z_m], dtype=np.float64)


def project_point(xyz: np.ndarray, intr: CameraIntrinsics) -> tuple[float, float]:
    """Project a 3D point (X, Y, Z) in meters back to 2D pixel (u, v)."""
    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    safe_z = z if abs(z) > 1e-6 else 1e-6
    u = intr.fx * x / safe_z + intr.cx
    v = intr.fy * y / safe_z + intr.cy
    return float(u), float(v)


def project_points(points_3d: np.ndarray, intr: CameraIntrinsics) -> np.ndarray:
    """Vectorized projection of (N, 3) 3D points to (N, 2) pixel coordinates."""
    if len(points_3d) == 0:
        return np.empty((0, 2), dtype=np.float64)
    z = np.where(np.abs(points_3d[:, 2]) > 1e-6, points_3d[:, 2], 1e-6)
    u = intr.fx * points_3d[:, 0] / z + intr.cx
    v = intr.fy * points_3d[:, 1] / z + intr.cy
    return np.column_stack([u, v])


def backproject_mask(
    mask: np.ndarray,
    depth_m: np.ndarray,
    intr: CameraIntrinsics,
    step: int = 2,
) -> np.ndarray:
    """Back-project valid pixels inside mask into (N, 3) 3D points in meters."""
    ys = np.arange(0, mask.shape[0], step)
    xs = np.arange(0, mask.shape[1], step)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    valid = (mask[gy, gx] > 0) & (depth_m[gy, gx] > 0.05)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64)
    u = gx[valid].astype(np.float64)
    v = gy[valid].astype(np.float64)
    z = depth_m[gy, gx][valid].astype(np.float64)
    x = (u - intr.cx) * z / intr.fx
    y = (v - intr.cy) * z / intr.fy
    return np.column_stack([x, y, z])


def create_charuco_board(
    squares_x: int = 7,
    squares_y: int = 5,
    square_length_m: float = 0.035,
    marker_length_m: float = 0.026,
):
    """Create a standard OpenCV ChArUco board and dictionary."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard(
        (squares_x, squares_y), square_length_m, marker_length_m, aruco_dict
    )
    return aruco_dict, board
