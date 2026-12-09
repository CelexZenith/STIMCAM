"""Unit tests for mesh_scanner geometry, 3D triangle pruning, and rendering."""

import numpy as np
from apps.mesh_scanner.export3d import build_calibrated_mesh_arrays, prune_triangles
from apps.mesh_scanner.geometry import contours_of, mesh_triangles
from apps.mesh_scanner.renderer import colour_for, draw, draw_3d_scene
from apps.mesh_scanner.scanner import scan
from stim_core.calibration import default_intrinsics
from stim_core.depth import lift_mesh_to_3d, project_3d_to_2d
from stim_core.types import Detection


def test_contours_of_empty_and_small_noise():
    empty = np.zeros((100, 100), dtype=np.uint8)
    assert contours_of(empty) == []
    tiny = np.zeros((100, 100), dtype=np.uint8)
    tiny[10:14, 10:14] = 1
    assert contours_of(tiny, min_area=40) == []


def test_contours_of_valid_shape():
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[20:80, 30:90] = 1
    assert len(contours_of(mask, min_area=40)) == 1


def test_mesh_triangles_inside_rectangle_and_concave_cutout():
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[30:150, 30:90] = 1
    mask[90:150, 30:150] = 1
    contours = contours_of(mask)
    tris = mesh_triangles(mask, contours, spacing=24)
    assert len(tris) > 0
    for tri in tris:
        cx, cy = tri.mean(axis=0).astype(int)
        assert mask[cy, cx] == 1


def test_mesh_triangles_empty_contours():
    assert mesh_triangles(np.zeros((100, 100), dtype=np.uint8), []) == []


def test_renderer_draw_modes_and_3d_scene():
    assert colour_for(42) == colour_for(42)
    frame = np.full((160, 160, 3), 120, dtype=np.uint8)
    mask = np.zeros((160, 160), dtype=np.uint8)
    mask[30:110, 30:110] = 1
    depth_m = np.full((160, 160), 1.5, dtype=np.float32)
    det = Detection(track_id=1, label="cup", confidence=0.92, mask=mask)

    for mode in ("outline", "mesh", "both"):
        out = draw(frame, [det], mode=mode, spacing=24)
        assert out.shape == frame.shape and out.sum() > 0

    tris = mesh_triangles(mask, contours_of(mask), spacing=24)
    verts_3d, tri_idx = lift_mesh_to_3d(tris, depth_m)
    assert len(tri_idx) == len(tris)
    pts_2d, zs = project_3d_to_2d(verts_3d, 160, 160, yaw=0.3, pitch=-0.1)
    assert pts_2d.shape == (len(verts_3d), 2) and np.all(zs > 0)

    scene = draw_3d_scene(frame, [det], depth_m)
    assert scene.shape == frame.shape and scene.sum() > 0


def test_scanner_live_wrap():
    frame = np.zeros((160, 160, 3), dtype=np.uint8)
    mask = np.zeros((160, 160), dtype=np.uint8)
    mask[30:130, 30:130] = 1
    nearness = np.linspace(0.0, 1.0, 160 * 160, dtype=np.float32).reshape(160, 160)
    wrapped = scan(frame, mask, nearness, spacing=16, bend=60, now=1.25)
    assert wrapped[30:130, 30:130].sum() > 0
    assert wrapped[0:20, 0:20].sum() == 0


def test_depth_jump_and_grazing_angle_pruner():
    # Flat frontoparallel vertices at Z=-1.0 + one background vertex at Z=-3.0
    verts = np.array(
        [
            [-0.1, -0.1, -1.0],
            [0.1, -0.1, -1.0],
            [0.0, 0.1, -1.0],
            [0.2, 0.1, -3.0],  # background jump vertex
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],  # flat foreground triangle -> MUST be kept
            [1, 3, 2],  # foreground-to-background bridge -> MUST be pruned
        ],
        dtype=np.int32,
    )
    kept = prune_triangles(verts, faces, tau_jump=0.05, max_grazing_deg=80.0)
    assert len(kept) == 1
    np.testing.assert_array_equal(kept[0], [0, 1, 2])


def test_build_calibrated_mesh_arrays_step_discontinuity():
    mask = np.ones((80, 80), dtype=np.uint8)
    depth_m = np.full((80, 80), 1.0, dtype=np.float32)
    depth_m[:, 40:] = 2.5  # sharp step between foreground and background
    intr = default_intrinsics(80, 80)
    res = build_calibrated_mesh_arrays(mask, depth_m, intr=intr, step=4, tau_jump=0.05)
    assert res is not None
    verts, faces = res
    # No triangle should span across the 1.0m -> 2.5m discontinuity
    for f in faces:
        zs = np.abs(verts[f, 2])
        assert (zs.max() - zs.min()) / zs.min() <= 0.05
