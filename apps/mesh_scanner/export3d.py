"""Calibrated 3D mesh building, depth-jump & grazing-angle pruning, Taubin smoothing, and TSDF fusion."""

import math
import os
import subprocess
import sys
import numpy as np
from stim_core.calibration import CameraIntrinsics, default_intrinsics


def build_calibrated_mesh_arrays(
    mask: np.ndarray,
    depth_m: np.ndarray,
    intr: CameraIntrinsics | None = None,
    step: int = 4,
    tau_jump: float = 0.05,
    max_grazing_deg: float = 80.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Back-project mask+metric depth to 3D and prune jump & grazing triangles."""
    h, w = mask.shape[:2]
    if intr is None:
        intr = default_intrinsics(w, h)

    ys = np.arange(0, h, step)
    xs = np.arange(0, w, step)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    m = (mask[gy, gx] > 0) & (depth_m[gy, gx] > 0.05)
    if int(m.sum()) < 4:
        return None

    u = gx[m].astype(np.float64)
    v = gy[m].astype(np.float64)
    z = depth_m[gy, gx][m].astype(np.float64)
    x = (u - intr.cx) * z / intr.fx
    y = -(v - intr.cy) * z / intr.fy  # Y-up for clean 3D viewer orientation
    verts = np.column_stack([x, y, -z]).astype(np.float64)

    idx = np.full(m.shape, -1, dtype=np.int32)
    idx[m] = np.arange(int(m.sum()), dtype=np.int32)
    a, b = idx[:-1, :-1], idx[:-1, 1:]
    c, e = idx[1:, :-1], idx[1:, 1:]
    full = (a >= 0) & (b >= 0) & (c >= 0) & (e >= 0)
    if not np.any(full):
        return None

    raw_faces = np.vstack([
        np.column_stack([a[full], c[full], b[full]]),
        np.column_stack([b[full], c[full], e[full]]),
    ]).astype(np.int32)

    kept_faces = prune_triangles(
        verts, raw_faces, tau_jump=tau_jump, max_grazing_deg=max_grazing_deg
    )
    if len(kept_faces) == 0:
        return None
    return verts, kept_faces


def prune_triangles(
    verts: np.ndarray,
    faces: np.ndarray,
    tau_jump: float = 0.05,
    max_grazing_deg: float = 80.0,
) -> np.ndarray:
    """Discard triangles with relative depth jumps > tau_jump or grazing angle > max_grazing_deg."""
    if len(faces) == 0:
        return faces

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]

    # Depth is |Z| (since Z = -z_cam or +z_cam)
    zs = np.abs(np.column_stack([v0[:, 2], v1[:, 2], v2[:, 2]]))
    z_min = np.maximum(zs.min(axis=1), 1e-6)
    z_max = zs.max(axis=1)
    r_jump = (z_max - z_min) / z_min
    jump_ok = r_jump <= tau_jump

    # Grazing angle check: |n . view_ray| >= cos(max_grazing_deg)
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1, keepdims=True)
    valid_norm = norms[:, 0] > 1e-9
    unit_n = np.divide(cross, np.maximum(norms, 1e-9))

    centroids = (v0 + v1 + v2) / 3.0
    c_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    view_ray = -np.divide(centroids, np.maximum(c_norms, 1e-9))

    cos_thresh = math.cos(math.radians(max_grazing_deg))
    dot = np.abs(np.sum(unit_n * view_ray, axis=1))
    grazing_ok = valid_norm & (dot >= cos_thresh)

    return faces[jump_ok & grazing_ok]


def depth_to_mesh(
    mask: np.ndarray,
    depth_m: np.ndarray,
    intr: CameraIntrinsics | None = None,
    step: int = 4,
    tau_jump: float = 0.05,
    max_grazing_deg: float = 80.0,
    taubin_iters: int = 10,
):
    """Build a pruned, Taubin-smoothed Open3D TriangleMesh."""
    import open3d as o3d

    arrays = build_calibrated_mesh_arrays(
        mask,
        depth_m,
        intr=intr,
        step=step,
        tau_jump=tau_jump,
        max_grazing_deg=max_grazing_deg,
    )
    if arrays is None:
        return None
    verts, faces = arrays
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(verts),
        o3d.utility.Vector3iVector(faces),
    )
    if taubin_iters > 0 and len(faces) > 0:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=taubin_iters)
    mesh.compute_vertex_normals()
    return mesh


def classify_primitive(points_3d: np.ndarray) -> str:
    """Classify a 3D object point cloud as 'box', 'cylinder', or 'mesh'."""
    if len(points_3d) < 20:
        return "mesh"
    centered = points_3d - points_3d.mean(axis=0, keepdims=True)
    cov = np.cov(centered, rowvar=False)
    eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    if eigvals[0] < 1e-9:
        return "mesh"
    r12 = eigvals[1] / eigvals[0]
    r23 = eigvals[2] / max(eigvals[1], 1e-9)
    # Elongated with roughly circular cross-section -> cylinder
    if r12 < 0.45 and r23 > 0.65:
        return "cylinder"
    # Distinct planar axes -> box
    if r23 < 0.45:
        return "box"
    return "mesh"


def save_and_view_mesh(
    mask: np.ndarray,
    depth_m: np.ndarray,
    path: str = "scans/scan.obj",
    intr: CameraIntrinsics | None = None,
    step: int = 4,
    export_stl_glb: bool = True,
) -> bool:
    """Save pruned, smoothed 3D mesh (.obj, .stl, .glb) and open Open3D viewer."""
    import open3d as o3d

    mesh = depth_to_mesh(mask, depth_m, intr=intr, step=step)
    if mesh is None:
        return False

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    o3d.io.write_triangle_mesh(path, mesh)

    if export_stl_glb:
        import trimesh

        stem, _ = os.path.splitext(path)
        tri = trimesh.Trimesh(
            vertices=np.asarray(mesh.vertices),
            faces=np.asarray(mesh.triangles),
            process=True,
        )
        tri.export(f"{stem}.stl")
        tri.export(f"{stem}.glb")

    viewer_code = (
        "import sys, open3d as o3d; "
        "m = o3d.io.read_triangle_mesh(sys.argv[1]); "
        "m.compute_vertex_normals(); "
        "o3d.visualization.draw_geometries([m], window_name='3D Scan Viewer', mesh_show_wireframe=True)"
    )
    subprocess.Popen([sys.executable, "-c", viewer_code, path])
    return True


class TSDFFusionSession:
    """Multi-view RGB-D TSDF fusion using Open3D ScalableTSDFVolume."""

    def __init__(self, intr: CameraIntrinsics, voxel_length: float = 0.008) -> None:
        import open3d as o3d

        self.intr = intr
        self.o3d_intr = o3d.camera.PinholeCameraIntrinsic(
            intr.width, intr.height, intr.fx, intr.fy, intr.cx, intr.cy
        )
        self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_length,
            sdf_trunc=voxel_length * 5.0,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )
        self._prev_rgbd = None
        self._prev_depth: np.ndarray | None = None
        self._pose = np.eye(4, dtype=np.float64)
        self.frame_count = 0

    def integrate(
        self,
        frame_bgr: np.ndarray,
        depth_m: np.ndarray,
        R_curr_prev_gyro: np.ndarray | None = None,
    ) -> int:
        """Integrate a new RGB-D frame via affine depth alignment + gyro-init odometry."""
        import open3d as o3d
        from apps.mesh_scanner.scanner import (
            align_monocular_depth_affine,
            mask_flying_pixels,
            track_rgbd_with_gyro_prior,
        )

        clean_depth = mask_flying_pixels(depth_m)
        if self._prev_depth is not None:
            aligned, _res, ok_align = align_monocular_depth_affine(clean_depth, self._prev_depth)
            if ok_align:
                clean_depth = aligned

        rgb = frame_bgr[:, :, ::-1].copy()
        depth_mm = np.clip(clean_depth * 1000.0, 0.0, 65535.0).astype(np.uint16)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb),
            o3d.geometry.Image(depth_mm),
            depth_scale=1000.0,
            depth_trunc=5.0,
            convert_rgb_to_intensity=False,
        )
        if self._prev_rgbd is not None:
            r_prior = (
                np.eye(3, dtype=np.float64)
                if R_curr_prev_gyro is None
                else np.asarray(R_curr_prev_gyro, dtype=np.float64)
            )
            ok, trans = track_rgbd_with_gyro_prior(self._prev_rgbd, rgbd, self.o3d_intr, r_prior)
            if ok:
                self._pose = self._pose @ np.linalg.inv(trans)

        self.volume.integrate(rgbd, self.o3d_intr, np.linalg.inv(self._pose))
        self._prev_rgbd = rgbd
        self._prev_depth = clean_depth
        self.frame_count += 1
        return self.frame_count

    def export_and_view(self, path: str = "scans/tsdf_scan.obj") -> bool:
        """Extract triangle mesh from TSDF volume, save to .obj, and open viewer."""
        import open3d as o3d

        if self.frame_count == 0:
            return False
        mesh = self.volume.extract_triangle_mesh()
        if len(mesh.triangles) == 0:
            return False
        mesh.compute_vertex_normals()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        o3d.io.write_triangle_mesh(path, mesh)
        viewer_code = (
            "import sys, open3d as o3d; "
            "m = o3d.io.read_triangle_mesh(sys.argv[1]); "
            "m.compute_vertex_normals(); "
            "o3d.visualization.draw_geometries([m], window_name='TSDF 3D Mesh', mesh_show_wireframe=True)"
        )
        subprocess.Popen([sys.executable, "-c", viewer_code, path])
        return True
