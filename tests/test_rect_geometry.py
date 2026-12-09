"""Unit tests for rect_camera 2D CAD geometry, 3D OBB fitting, and rendering."""

import numpy as np
from apps.rect_camera.obb3d import fit_obb_from_points
from apps.rect_camera.rect_geometry import cad_brackets, oriented_rect
from apps.rect_camera.renderer import draw
from stim_core.types import Detection


def test_oriented_rect_and_cad_brackets():
    mask = np.zeros((160, 160), dtype=np.uint8)
    mask[40:120, 50:110] = 1
    res = oriented_rect(mask, min_area=40)
    assert res is not None
    box, center, size, _ = res
    assert box.shape == (4, 2)
    assert 70 <= center[0] <= 90 and 70 <= center[1] <= 90
    assert min(size) > 50
    assert len(cad_brackets(50, 40, 60, 80)) == 12


def test_fit_obb_synthetic_box_extents():
    # Synthetic 3D box point cloud of size 20 x 10 x 15 cm = 0.20 x 0.10 x 0.15 m
    xs = np.linspace(-0.10, 0.10, 15)
    ys = np.linspace(-0.05, 0.05, 10)
    zs = np.linspace(1.00, 1.15, 12)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    obb = fit_obb_from_points(
        pts, plane_normal=np.array([0.0, 1.0, 0.0]), use_outlier_filter=False
    )
    assert obb is not None
    ext_sorted = sorted(obb.extents_cm)
    assert abs(ext_sorted[0] - 10.0) <= 0.5
    assert abs(ext_sorted[1] - 15.0) <= 0.5
    assert abs(ext_sorted[2] - 20.0) <= 0.5


def test_renderer_2d_and_3d_obb_modes():
    frame = np.zeros((160, 160, 3), dtype=np.uint8)
    mask = np.zeros((160, 160), dtype=np.uint8)
    mask[30:120, 40:130] = 1
    depth_m = np.full((160, 160), 1.4, dtype=np.float32)
    depth_m[30:120, 40:130] = np.linspace(1.2, 1.4, 90)[None, :]
    det = Detection(track_id=3, label="phone", confidence=0.88, mask=mask)

    for mode in ("both", "oriented", "axis", "3d_obb"):
        out = draw(frame, [det], mode=mode, depth_m=depth_m)
        assert out.shape == frame.shape and out.sum() > 0
