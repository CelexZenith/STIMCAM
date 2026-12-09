"""Production mesh cleanup, decimation, xatlas UV unwrapping, RGB baking, and .glb/.usdz export."""

from dataclasses import dataclass
import os
import zipfile
import numpy as np
from PIL import Image
from apps.mesh_scanner.export3d import build_calibrated_mesh_arrays
from stim_core.calibration import CameraIntrinsics, default_intrinsics


@dataclass
class BakedMesh:
    """Cleaned, decimated, UV-unwrapped mesh with projected RGB texture."""

    vertices: np.ndarray     # (V, 3) float32
    faces: np.ndarray        # (F, 3) int32
    uvs: np.ndarray          # (V, 2) float32 in [0, 1]
    texture_rgb: np.ndarray  # (H_tex, W_tex, 3) uint8


def cleanup_and_decimate(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_faces: int = 20000,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove non-manifold edges/holes and decimate to target_faces (PyMeshLab or Open3D)."""
    if len(faces) == 0:
        return vertices.astype(np.float32), faces.astype(np.int32)

    try:
        import pymeshlab

        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=vertices, face_matrix=faces))
        ms.meshing_repair_non_manifold_edges()
        ms.meshing_remove_duplicate_faces()
        ms.meshing_remove_unreferenced_vertices()
        if len(faces) > target_faces:
            ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(target_faces))
        m = ms.current_mesh()
        return m.vertex_matrix().astype(np.float32), m.face_matrix().astype(np.int32)
    except ImportError:
        pass

    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices.astype(np.float64)),
        o3d.utility.Vector3iVector(faces.astype(np.int32)),
    )
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_non_manifold_edges()
    if len(mesh.triangles) > target_faces:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=int(target_faces))
    return (
        np.asarray(mesh.vertices, dtype=np.float32),
        np.asarray(mesh.triangles, dtype=np.int32),
    )


def unwrap_uvs(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unwrap mesh UVs via xatlas if installed, else normalized planar XY projection."""
    if len(vertices) == 0 or len(faces) == 0:
        return vertices, faces, np.zeros((0, 2), dtype=np.float32)

    try:
        import xatlas

        vmapping, indices, uvs = xatlas.parametrize(vertices.astype(np.float32), faces.astype(np.uint32))
        return (
            vertices[vmapping].astype(np.float32),
            indices.astype(np.int32),
            np.clip(uvs, 0.0, 1.0).astype(np.float32),
        )
    except ImportError:
        pass

    xy = vertices[:, :2].astype(np.float32)
    mins = xy.min(axis=0)
    span = np.maximum(xy.max(axis=0) - mins, 1e-5)
    uvs = np.clip((xy - mins) / span, 0.0, 1.0).astype(np.float32)
    return vertices.astype(np.float32), faces.astype(np.int32), uvs


def project_rgb_to_uv(
    vertices: np.ndarray,
    uvs: np.ndarray,
    frame_bgr: np.ndarray,
    intr: CameraIntrinsics,
    tex_size: int = 512,
) -> np.ndarray:
    """Project RGB frame colors onto vertices and splat into a UV texture atlas."""
    tex = np.full((tex_size, tex_size, 3), 180, dtype=np.uint8)
    if len(vertices) == 0 or len(uvs) == 0:
        return tex

    h_img, w_img = frame_bgr.shape[:2]
    rgb = frame_bgr[:, :, ::-1]
    # Note: export3d vertices use Y-up and Z = -z_cam
    z_cam = -vertices[:, 2]
    valid = z_cam > 0.05
    if not np.any(valid):
        return tex

    u_img = np.round((vertices[valid, 0] * intr.fx / z_cam[valid]) + intr.cx).astype(np.int32)
    v_img = np.round((-vertices[valid, 1] * intr.fy / z_cam[valid]) + intr.cy).astype(np.int32)
    in_bounds = (u_img >= 0) & (u_img < w_img) & (v_img >= 0) & (v_img < h_img)
    if not np.any(in_bounds):
        return tex

    colors = rgb[v_img[in_bounds], u_img[in_bounds]]
    uv_v = uvs[valid][in_bounds]
    tx = np.clip(np.round(uv_v[:, 0] * (tex_size - 1)).astype(np.int32), 0, tex_size - 1)
    ty = np.clip(np.round((1.0 - uv_v[:, 1]) * (tex_size - 1)).astype(np.int32), 0, tex_size - 1)
    tex[ty, tx] = colors
    return tex


def bake_mesh_from_rgbd(
    mask: np.ndarray,
    depth_m: np.ndarray,
    frame_bgr: np.ndarray,
    intr: CameraIntrinsics | None = None,
    step: int = 4,
    target_faces: int = 20000,
    tex_size: int = 512,
) -> BakedMesh | None:
    """Build, clean, decimate, UV-unwrap, and texture-bake an RGB-D mesh."""
    h, w = mask.shape[:2]
    if intr is None:
        intr = default_intrinsics(w, h)

    arrays = build_calibrated_mesh_arrays(mask, depth_m, intr=intr, step=step)
    if arrays is None:
        return None
    raw_v, raw_f = arrays
    clean_v, clean_f = cleanup_and_decimate(raw_v, raw_f, target_faces=target_faces)
    uv_v, uv_f, uvs = unwrap_uvs(clean_v, clean_f)
    tex = project_rgb_to_uv(uv_v, uvs, frame_bgr, intr, tex_size=tex_size)
    return BakedMesh(vertices=uv_v, faces=uv_f, uvs=uvs, texture_rgb=tex)


def export_baked_glb_and_usdz(
    baked: BakedMesh,
    out_stem: str,
) -> dict[str, str]:
    """Export BakedMesh to production .glb (embedded PBR texture) and .usdz."""
    import trimesh

    os.makedirs(os.path.dirname(out_stem) or ".", exist_ok=True)
    img = Image.fromarray(baked.texture_rgb)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=img,
        metallicFactor=0.0,
        roughnessFactor=0.85,
    )
    visual = trimesh.visual.TextureVisuals(uv=baked.uvs, material=material)
    tri = trimesh.Trimesh(
        vertices=baked.vertices,
        faces=baked.faces,
        visual=visual,
        process=False,
    )

    glb_path = f"{out_stem}.glb"
    tri.export(glb_path)

    usdz_path = f"{out_stem}.usdz"
    _write_usdz(baked, usdz_path, img)
    return {"glb": glb_path, "usdz": usdz_path}


def _write_usdz(baked: BakedMesh, usdz_path: str, tex_img: Image.Image) -> None:
    """Write a minimal valid USDZ archive containing USDA mesh + PNG texture."""
    stem_dir = os.path.dirname(usdz_path) or "."
    tex_path = os.path.join(stem_dir, "_baked_albedo.png")
    usda_path = os.path.join(stem_dir, "_baked_scene.usda")
    tex_img.save(tex_path)

    pts_str = ", ".join(f"({v[0]:.5f}, {v[1]:.5f}, {v[2]:.5f})" for v in baked.vertices)
    counts_str = ", ".join(["3"] * len(baked.faces))
    idx_str = ", ".join(f"{f[0]}, {f[1]}, {f[2]}" for f in baked.faces)

    usda = f"""#usda 1.0
(
    defaultPrim = "STIMMesh"
    metersPerUnit = 1.0
    upAxis = "Y"
)

def Mesh "STIMMesh"
{{
    int[] faceVertexCounts = [{counts_str}]
    int[] faceVertexIndices = [{idx_str}]
    point3f[] points = [{pts_str}]
}}
"""
    with open(usda_path, "w", encoding="utf-8") as f:
        f.write(usda)

    with zipfile.ZipFile(usdz_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(usda_path, arcname="scene.usda")
        zf.write(tex_path, arcname="albedo.png")

    for tmp in (usda_path, tex_path):
        if os.path.exists(tmp):
            os.remove(tmp)
