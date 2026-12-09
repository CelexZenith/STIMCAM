"""Unit tests for Manhattan-World anchoring, Z-buffer occlusion, SceneGraph, Air Tape Measure, and primitives."""

import numpy as np
from apps.mesh_scanner.export3d import classify_primitive
from apps.rect_camera.obb3d import fit_manhattan_frame
from apps.rect_camera.renderer import draw_occluded_edge
from stim_core.calibration import default_intrinsics
from stim_core.hand_measure import cast_finger_ray, measure_3d_distance_cm
from stim_core.scene_graph import SceneGraph, semantic_sanity_check


def test_manhattan_world_floor_and_wall():
    # Synthetic floor (y = 0.5m) + wall (z = 2.0m)
    intr = default_intrinsics(160, 120)
    depth_m = np.full((120, 160), 2.0, dtype=np.float32)
    # Bottom half slopes closer as a horizontal floor plane
    for v in range(60, 120):
        y_cam = (v - intr.cy) / intr.fy
        if y_cam > 0.05:
            depth_m[v, :] = min(2.0, 0.5 / y_cam)

    rf = fit_manhattan_frame(depth_m, intr, step=4)
    assert rf is not None
    # Check orthonormal basis
    assert abs(np.linalg.norm(rf.nx) - 1.0) < 1e-5
    assert abs(np.linalg.norm(rf.ny) - 1.0) < 1e-5
    assert abs(np.linalg.norm(rf.nz) - 1.0) < 1e-5
    assert abs(np.dot(rf.nx, rf.ny)) < 1e-5
    assert abs(np.dot(rf.ny, rf.nz)) < 1e-5


def test_z_buffer_occluded_edge_drawing():
    out = np.zeros((100, 100, 3), dtype=np.uint8)
    depth_m = np.full((100, 100), 2.0, dtype=np.float32)
    depth_m[:, 45:55] = 0.8  # foreground pole at 0.8m occluding a 1.8m edge

    draw_occluded_edge(out, (10.0, 50.0), (90.0, 50.0), 1.8, 1.8, depth_m, (0, 255, 0))
    # Visible left/right segments should be bright green, center occluded segment dimmer/dashed
    assert out[50, 20, 1] > 200
    assert out[:, 48:52, 1].max() < 200


def test_scene_graph_edges_query_and_watchdog(tmp_path):
    sg = SceneGraph(persist_path=str(tmp_path / "sg.json"))
    sg.upsert(1, "bottle", (0.0, 0.0, 1.2), (7.0, 20.0, 7.0), 0.9, 10.0)
    sg.upsert(2, "desk", (0.0, 0.4, 1.2), (100.0, 75.0, 60.0), 0.95, 10.0)
    edges = sg.infer_edges()
    assert any(e.subject_id == 1 and e.predicate == "ON" and e.object_id == 2 for e in edges)

    assert len(sg.query_label("bottle")) == 1
    assert semantic_sanity_check("air conditioner", 0.2) is False
    assert semantic_sanity_check("chair", 2.5) is False
    assert semantic_sanity_check("chair", 0.5) is True

    sg.capture_baseline()
    sg.upsert(1, "bottle", (0.5, 0.0, 1.2), (7.0, 20.0, 7.0), 0.9, 12.0)  # moved > 15cm
    sg.upsert(3, "cup", (0.2, 0.0, 1.0), (8.0, 10.0, 8.0), 0.85, 12.0)    # added
    diff = sg.diff_baseline()
    assert len(diff["moved"]) == 1
    assert len(diff["added"]) == 1

    sg.save_json()
    sg2 = SceneGraph(persist_path=str(tmp_path / "sg.json"))
    sg2.load_json()
    assert 1 in sg2.nodes and 3 in sg2.nodes


def test_air_tape_measure_and_primitive_classification():
    p1 = np.array([0.0, 0.0, 1.0])
    p2 = np.array([0.3, 0.4, 1.0])
    assert abs(measure_3d_distance_cm(p1, p2) - 50.0) < 1e-6

    intr = default_intrinsics(100, 100)
    depth_m = np.full((100, 100), 1.5, dtype=np.float32)
    hit = cast_finger_ray((40.0, 60.0), (50.0, 50.0), depth_m, intr)
    assert hit is not None
    assert abs(hit[1][2] - 1.5) < 1e-6

    # Elongated cylinder point cloud
    t = np.linspace(0, 2 * np.pi, 40)
    z = np.linspace(0, 0.5, 20)
    tt, zz = np.meshgrid(t, z)
    cyl_pts = np.column_stack([0.05 * np.cos(tt).ravel(), 0.05 * np.sin(tt).ravel(), zz.ravel()])
    assert classify_primitive(cyl_pts) == "cylinder"
