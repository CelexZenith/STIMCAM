"""Unit tests for STIM P0-P2 upgrade implementation guide."""

import os
import numpy as np
from apps.mesh_scanner.scanner import align_monocular_depth_affine, mask_flying_pixels
from apps.rect_camera.obb3d import (
    estimate_floor_y_1d,
    fit_gravity_aligned_obb,
    gravity_rotation_matrix,
)
from stim_core.auto_scale import ADULT_IPD_M, AutoScaleCalibrator
from stim_core.cad_export import export_obbs_to_parametric_step
from stim_core.depth import fast_guided_filter
from stim_core.imu_stream import IMURingBuffer
from stim_core.scene_graph import SceneEdge, snap_contact_obbs


def test_imu_ring_buffer_latency_and_wiggle_sync():
    rb = IMURingBuffer(max_seconds=2.0, nominal_hz=100)
    rb.latency_offset_s = 0.08
    # Push 100 Hz samples from t=0.0 to 1.5s with a clear gyro pulse around t=0.5s
    imu_t = np.arange(0.0, 1.5, 0.01)
    for t in imu_t:
        wz = 1.5 if 0.40 <= t <= 0.70 else 0.0
        rb.push(t, np.array([0.0, 9.81, 0.0]), np.array([0.0, 0.0, wz]))

    R = rb.integrate_rotation(0.48, 0.58)  # compensated -> 0.40..0.50
    assert R.shape == (3, 3) and np.isclose(np.linalg.det(R), 1.0, atol=1e-6)
    assert not np.allclose(R, np.eye(3))

    # Camera signal lags IMU by ~0.08s
    cam_t = np.arange(0.1, 1.4, 0.02)
    cam_w = np.array([1.5 if 0.48 <= t <= 0.78 else 0.0 for t in cam_t])
    est_lag = rb.estimate_latency_offset(cam_t, cam_w, max_lag_s=0.25)
    assert 0.04 <= est_lag <= 0.14


def test_gravity_aligned_obb_and_floor_1d():
    g_cam = np.array([0.0, 1.0, 0.0])  # camera upright (Y-down)
    R_wc = gravity_rotation_matrix(g_cam)
    assert np.allclose(R_wc @ g_cam, np.array([0.0, -1.0, 0.0]), atol=1e-6)

    rng = np.random.default_rng(7)
    box_pts = rng.uniform([-0.2, -0.3, 1.2], [0.2, 0.1, 1.6], size=(200, 3))
    obb = fit_gravity_aligned_obb(box_pts, g_cam)
    assert obb is not None
    assert obb.corners_3d.shape == (8, 3)
    assert all(e > 5.0 for e in obb.extents_cm)

    floor_pts = np.column_stack([rng.uniform(-1, 1, 100), np.full(100, -0.8), rng.uniform(1, 3, 100)])
    obj_pts = np.column_stack([rng.uniform(-0.2, 0.2, 100), rng.uniform(-0.3, 0.3, 100), rng.uniform(1, 2, 100)])
    y_floor = estimate_floor_y_1d(np.vstack([floor_pts, obj_pts]))
    assert np.isclose(y_floor, -0.8, atol=0.05)


def test_fast_guided_filter():
    guide = np.zeros((120, 160, 3), dtype=np.uint8)
    guide[:, 80:] = 255
    depth_low = np.full((30, 40), 1.0, dtype=np.float32)
    depth_low[:, 20:] = 3.0
    out = fast_guided_filter(guide, depth_low, radius=8, eps=1e-3, subsample=4)
    assert out.shape == (120, 160) and out.dtype == np.float32
    assert float(out[:, :60].mean()) < 1.5 and float(out[:, 100:].mean()) > 2.5


def test_flying_pixels_and_affine_alignment():
    depth = np.full((60, 80), 2.0, dtype=np.float32)
    depth[:, 40:] = 4.0
    cleaned = mask_flying_pixels(depth, grad_thresh=0.5)
    assert cleaned[30, 40] == 0.0 and cleaned[30, 10] == 2.0

    z_ref = np.full((60, 80), 2.0, dtype=np.float32)
    z_pred = (z_ref - 0.15) / 1.25  # affine drift
    aligned, med_res, ok = align_monocular_depth_affine(z_pred, z_ref)
    assert ok and med_res < 0.01
    assert np.allclose(aligned, z_ref, atol=0.01)


def test_auto_scale_mad_lock():
    cal = AutoScaleCalibrator()
    fx = 500.0
    z_true = 1.0
    ipd_px = (fx * ADULT_IPD_M) / z_true
    z_pred = 2.0  # true scale alpha = 0.5

    locked = False
    alpha = 1.0
    for _ in range(16):
        alpha, locked = cal.update_from_face_iris_guarded(
            (300.0, 240.0), (300.0 + ipd_px, 240.0), z_pred, fx, face_yaw_deg=2.0
        )
    assert locked is True and np.isclose(alpha, 0.5, atol=1e-3)

    # Oblique yaw > 15 deg should be ignored
    alpha2, locked2 = cal.update_from_face_iris_guarded(
        (300.0, 240.0), (320.0, 240.0), 1.0, fx, face_yaw_deg=30.0
    )
    assert locked2 is True and np.isclose(alpha2, 0.5, atol=1e-3)


def test_snap_contact_obbs_and_parametric_step(tmp_path):
    g_cam = np.array([0.0, 1.0, 0.0])
    rng = np.random.default_rng(1)
    # Parent desk in Y-down: y in [0.0, 0.4] -> top at y=0.0
    desk = fit_gravity_aligned_obb(rng.uniform([-0.5, 0.0, 1.5], [0.5, 0.4, 2.0], (100, 3)), g_cam)
    # Child laptop floating 5cm above desk: y in [-0.25, -0.05] -> bottom at y=-0.05
    laptop = fit_gravity_aligned_obb(rng.uniform([-0.15, -0.25, 1.6], [0.15, -0.05, 1.85], (100, 3)), g_cam)
    assert desk is not None and laptop is not None

    edges = [SceneEdge(subject_id=2, predicate="ON", object_id=1)]
    snapped = snap_contact_obbs(edges, {1: desk, 2: laptop}, y_up=False)
    assert snapped == 1

    step_path = export_obbs_to_parametric_step([desk, laptop], out_path=str(tmp_path / "obbs.step"), names=["desk", "laptop"])
    assert os.path.exists(step_path)
    with open(step_path, "r", encoding="utf-8") as f:
        txt = f.read()
    assert "ISO-10303-21;" in txt
