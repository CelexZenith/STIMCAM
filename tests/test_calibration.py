"""Unit tests for camera intrinsics, back-projection/re-projection, and affine scale fit."""

import numpy as np
from stim_core.calibration import (
    backproject_mask,
    backproject_pixel,
    default_intrinsics,
    load_intrinsics,
    project_point,
    save_intrinsics,
)
from stim_core.depth import fit_affine_scale


def test_projection_backprojection_roundtrip():
    intr = default_intrinsics(640, 480)
    rng = np.random.default_rng(42)
    for _ in range(50):
        u = float(rng.uniform(0, 640))
        v = float(rng.uniform(0, 480))
        z = float(rng.uniform(0.4, 5.0))
        xyz = backproject_pixel(u, v, z, intr)
        u2, v2 = project_point(xyz, intr)
        assert abs(u2 - u) < 1e-5
        assert abs(v2 - v) < 1e-5


def test_save_and_load_intrinsics_with_resolution_scaling(tmp_path):
    intr = default_intrinsics(1280, 720)
    intr.affine_alpha = 1.08
    intr.affine_beta = -0.05
    p = str(tmp_path / "intr.json")
    save_intrinsics(intr, p)

    loaded = load_intrinsics(p, width=640, height=360)
    assert abs(loaded.fx - intr.fx * 0.5) < 1e-6
    assert abs(loaded.cy - intr.cy * 0.5) < 1e-6
    assert abs(loaded.affine_alpha - 1.08) < 1e-6


def test_fit_affine_scale():
    z_pred = [1.0, 2.0, 3.0]
    z_true = [1.2, 2.4, 3.6]
    alpha, beta = fit_affine_scale(z_pred, z_true)
    assert abs(alpha - 1.2) < 1e-6
    assert abs(beta) < 1e-6


def test_backproject_mask():
    intr = default_intrinsics(100, 100)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[40:60, 40:60] = 1
    depth = np.full((100, 100), 2.0, dtype=np.float32)
    pts = backproject_mask(mask, depth, intr, step=2)
    assert len(pts) == 100
    assert np.allclose(pts[:, 2], 2.0)
