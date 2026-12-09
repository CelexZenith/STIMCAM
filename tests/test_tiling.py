"""Unit tests for snapshot tiling, box shifting, NMS, and app controls."""

import numpy as np
from apps.mesh_scanner.controls import AppState as MeshAppState, handle_key as mesh_handle_key
from apps.rect_camera.controls import AppState as RectAppState, handle_key as rect_handle_key
from stim_core.config import BaseConfig
from stim_core.snapshot import compute_tiles, nms_boxes, shift_boxes


def test_compute_tiles_small_and_hd():
    assert compute_tiles(400, 300, tile_size=640, overlap=0.2) == [(0, 0, 400, 300)]
    assert compute_tiles(0, 300) == []

    w, h = 1280, 720
    tiles = compute_tiles(w, h, tile_size=640, overlap=0.2)
    covered = np.zeros((h, w), dtype=bool)
    for x1, y1, x2, y2 in tiles:
        covered[y1:y2, x1:x2] = True
    assert covered.all()


def test_shift_boxes_and_nms():
    boxes = np.array([[10, 20, 50, 60]], dtype=np.float32)
    shifted = shift_boxes(boxes, 100, 200)
    np.testing.assert_array_equal(shifted, np.array([[110, 220, 150, 260]], dtype=np.float32))

    dup_boxes = np.array(
        [[100, 100, 200, 200], [105, 105, 202, 202], [400, 400, 500, 500]],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.7, 0.85], dtype=np.float32)
    assert set(nms_boxes(dup_boxes, scores, 0.25, 0.5)) == {0, 2}


def test_mesh_and_rect_controls():
    cfg = BaseConfig()
    ms = MeshAppState(conf=cfg.conf)
    mesh_handle_key(ord("p"), ms, cfg)
    assert ms.show_profiler is True
    mesh_handle_key(ord("m"), ms, cfg)
    assert ms.draw_mode == "outline"
    mesh_handle_key(ord("f"), ms, cfg)
    assert ms.face_mesh is True

    rs = RectAppState(conf=cfg.conf)
    rect_handle_key(ord("m"), rs, cfg)
    assert rs.draw_mode == "oriented"
    rect_handle_key(ord("m"), rs, cfg)
    assert rs.draw_mode == "axis"
    rect_handle_key(ord("m"), rs, cfg)
    assert rs.draw_mode == "3d_obb"
    rect_handle_key(ord("d"), rs, cfg)
    assert rs.show_distance is False
