"""Unit and integration tests for STIM Frontier Capabilities & Pro-CAD modules."""

import json
import os
import socket
import time
import zipfile
import numpy as np
from apps.mesh_scanner.bake3d import bake_mesh_from_rgbd, export_baked_glb_and_usdz
from apps.rect_camera.renderer import draw
from stim_core.auto_scale import (
    A4_HEIGHT_M,
    A4_WIDTH_M,
    ADULT_IPD_M,
    AutoScaleCalibrator,
    estimate_a4_distance_m,
    estimate_ipd_distance_m,
)
from stim_core.cad_bridge import CADBridgeServer
from stim_core.cad_export import CADPrimitive, export_primitives_to_step
from stim_core.calibration import default_intrinsics
from stim_core.depth_repair import repair_mirror_glass_depth
from stim_core.imu_stream import (
    ComplementaryGravityFilter,
    IMUSample,
    IMUStream,
    gravity_alignment_rotation,
    gyro_homography,
    parse_imu_packet,
    prewarp_box,
    prewarp_mask,
)
from stim_core.normal_refine import normals_from_depth, refine_depth_with_normals
from stim_core.orient3d import OrientAnythingWorker, angles_to_orientation, estimate_geometric_orientation
from stim_core.remote_backend import LocalOpenVINOBackend, create_frontier_backend
from stim_core.track_memory import TrackMemory
from stim_core.types import Detection


def test_imu_gravity_and_gyro_homography():
    filt = ComplementaryGravityFilter(alpha=0.8)
    # Tilted phone: gravity along [0, 0.8, 0.6]
    g_true = np.array([0.0, 0.8, 0.6])
    accel = g_true * 9.81
    for i in range(15):
        g_est = filt.update(accel, np.zeros(3), timestamp_s=i * 0.02)
    assert np.allclose(g_est, g_true, atol=0.15)

    R_align = gravity_alignment_rotation(g_est, target_up=np.array([0.0, -1.0, 0.0]))
    aligned_up = R_align @ (-g_est)
    assert np.allclose(aligned_up, np.array([0.0, -1.0, 0.0]), atol=1e-5)

    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    H = gyro_homography(K, np.array([0.0, 0.5, 0.0]), dt=0.05)
    nx1, ny1, nx2, ny2 = prewarp_box((300.0, 220.0, 340.0, 260.0), H)
    assert nx2 > nx1 and ny2 > ny1

    mask = np.zeros((120, 160), dtype=np.uint8)
    mask[40:80, 60:100] = 255
    warped = prewarp_mask(mask, H)
    assert warped.shape == mask.shape and warped.sum() > 0

    s_ws = parse_imu_packet('{"accel":[0,9.8,0],"gyro":[0.1,0,0],"timestamp":1.5}')
    s_csv = parse_imu_packet("0.0,9.81,0.0,0.0,0.0,0.2", now_s=2.0)
    assert s_ws is not None and np.isclose(s_ws.timestamp_s, 1.5)
    assert s_csv is not None and np.isclose(s_csv.gyro[2], 0.2)

    stream = IMUStream()
    stream.push_sample(IMUSample(0.0, np.array([0.0, 9.81, 0.0]), np.array([0.0, 0.0, 0.0])))
    stream.push_sample(IMUSample(0.05, np.array([0.0, 9.81, 0.0]), np.array([0.0, 1.0, 0.0])))
    R_delta = stream.consume_delta_rotation()
    assert R_delta.shape == (3, 3) and np.isclose(np.linalg.det(R_delta), 1.0, atol=1e-6)


def test_track_memory_prewarp_gyro():
    tm = TrackMemory(n_confirm=1)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    mask = np.zeros((120, 160), dtype=np.uint8)
    mask[40:70, 50:90] = 255
    tm.update(frame, [Detection(track_id=1, label="chair", confidence=0.9, mask=mask)])
    K = np.array([[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]])
    H = gyro_homography(K, np.array([0.0, 0.2, 0.0]), dt=0.05)
    tm.prewarp_gyro(H)
    assert 1 in tm._tracks and tm._tracks[1].last_det.mask.sum() > 0


def test_mirror_and_glass_depth_inpainting():
    intr = default_intrinsics(160, 120)
    # Flat wall at Z = 2.0m, with a mirror hole/spike at center Z = 8.0m
    depth_m = np.full((120, 160), 2.0, dtype=np.float32)
    m_bad = np.zeros((120, 160), dtype=np.uint8)
    m_bad[40:80, 55:105] = 255
    depth_m[m_bad > 0] = 8.0

    dets = [Detection(track_id=1, label="mirror", confidence=0.95, mask=m_bad)]
    repaired, rep_mask = repair_mirror_glass_depth(depth_m, dets, intr=intr, ring_px=15)
    assert np.any(rep_mask > 0)
    assert np.allclose(repaired[m_bad > 0], 2.0, atol=0.05)


def test_auto_scale_ipd_and_a4():
    intr = default_intrinsics(640, 480)
    z_true_expected = 1.2
    d_px = (intr.fx * ADULT_IPD_M) / z_true_expected
    z_est = estimate_ipd_distance_m((300.0, 240.0), (300.0 + d_px, 240.0), intr.fx)
    assert z_est is not None and np.isclose(z_est, z_true_expected, atol=1e-3)

    # A4 sheet at 1.0m
    w_px = int(round(intr.fx * A4_WIDTH_M / 1.0))
    h_px = int(round(intr.fx * A4_HEIGHT_M / 1.0))
    a4_mask = np.zeros((480, 640), dtype=np.uint8)
    a4_mask[100 : 100 + h_px, 200 : 200 + w_px] = 255
    z_a4 = estimate_a4_distance_m(a4_mask, intr.fx)
    assert z_a4 is not None and np.isclose(z_a4, 1.0, atol=0.05)

    cal = AutoScaleCalibrator()
    pred_depth = np.full((480, 640), 2.0, dtype=np.float32)  # 2x too far -> alpha ~ 0.5
    alpha = cal.update_from_detections(
        [Detection(track_id=7, label="A4 paper", confidence=0.9, mask=a4_mask)],
        pred_depth,
        intr,
    )
    assert alpha is not None and np.isclose(alpha, 0.5, atol=0.05)


def test_orient3d_and_renderer_gizmo():
    ori = angles_to_orientation(30.0, 10.0, 0.0)
    assert np.isclose(np.linalg.norm(ori.front_vector), 1.0)
    assert ori.axes_matrix.shape == (3, 3)

    crop = np.full((64, 64, 3), 120, dtype=np.uint8)
    geo = estimate_geometric_orientation(crop, label="water bottle")
    assert geo.is_symmetric is True

    worker = OrientAnythingWorker(use_neural=False)
    worker.submit_if_new(42, crop, label="chair")
    deadline = time.perf_counter() + 2.0
    res = None
    while time.perf_counter() < deadline:
        res = worker.get(42)
        if res is not None:
            break
        time.sleep(0.02)
    worker.close()
    assert res is not None

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    depth = np.full((240, 320), 1.5, dtype=np.float32)
    depth[100:140, 130:190] = 1.42
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[80:160, 110:210] = 255
    out = draw(
        frame,
        [Detection(track_id=42, label="chair", confidence=0.9, mask=mask)],
        mode="3d_obb",
        depth_m=depth,
        plane_normal=np.array([0.0, -1.0, 0.0]),
        orientations={42: res},
    )
    assert out.shape == frame.shape and out.sum() > 0


def test_normal_refine_and_remote_backend():
    intr = default_intrinsics(120, 90)
    # Tilted plane Z = 1.5 + 0.002 * (u - 60)
    u = np.arange(120, dtype=np.float32)[None, :]
    z_clean = np.broadcast_to(1.5 + 0.002 * (u - 60.0), (90, 120)).copy()
    normals = normals_from_depth(z_clean, intr=intr)
    rng = np.random.default_rng(0)
    z_noisy = z_clean + rng.normal(0.0, 0.03, size=z_clean.shape).astype(np.float32)
    z_ref = refine_depth_with_normals(z_noisy, normals, intr=intr, iters=15)
    err_before = float(np.mean(np.abs(z_noisy[5:-5, 5:-5] - z_clean[5:-5, 5:-5])))
    err_after = float(np.mean(np.abs(z_ref[5:-5, 5:-5] - z_clean[5:-5, 5:-5])))
    assert err_after < err_before

    local = create_frontier_backend("local")
    assert isinstance(local, LocalOpenVINOBackend)
    n_est = local.estimate_normals(np.zeros((90, 120, 3), dtype=np.uint8), depth_m=z_clean, intr=intr)
    assert n_est.shape == (90, 120, 3)


def test_bake3d_and_cad_export_and_bridge(tmp_path):
    intr = default_intrinsics(160, 120)
    frame = np.full((120, 160, 3), 200, dtype=np.uint8)
    depth = np.full((120, 160), 1.5, dtype=np.float32)
    mask = np.zeros((120, 160), dtype=np.uint8)
    mask[20:100, 30:130] = 255

    baked = bake_mesh_from_rgbd(mask, depth, frame, intr=intr, step=4, target_faces=500, tex_size=128)
    assert baked is not None and len(baked.faces) > 0 and baked.texture_rgb.shape == (128, 128, 3)

    paths = export_baked_glb_and_usdz(baked, str(tmp_path / "asset"))
    assert os.path.exists(paths["glb"]) and os.path.getsize(paths["glb"]) > 0
    assert os.path.exists(paths["usdz"])
    with zipfile.ZipFile(paths["usdz"], "r") as zf:
        assert "scene.usda" in zf.namelist() and "albedo.png" in zf.namelist()

    step_path = export_primitives_to_step(
        [
            CADPrimitive("desk", "box", (0.0, 0.0, 1.5), (1.2, 0.75, 0.6)),
            CADPrimitive("bottle", "cylinder", (0.2, 0.4, 1.3), (0.08, 0.22, 0.08)),
        ],
        out_path=str(tmp_path / "scene.step"),
    )
    assert os.path.exists(step_path)
    with open(step_path, "r", encoding="utf-8") as f:
        step_txt = f.read()
    assert "ISO-10303-21;" in step_txt and "END-ISO-10303-21;" in step_txt

    srv = CADBridgeServer(host="127.0.0.1", port=0)
    s_srv, s_cli = socket.socketpair()
    srv._clients.append(s_srv)
    try:
        sent = srv.send_scene_update(
            [{"track_id": 1, "label": "desk"}],
            plane_normal=np.array([0.0, -1.0, 0.0]),
        )
        assert sent == 1
        line = s_cli.recv(4096).decode("utf-8").strip()
        msg = json.loads(line)
        assert msg["type"] == "scene_update" and msg["obbs"][0]["label"] == "desk"
    finally:
        s_cli.close()
        srv.close()
