"""Unit tests for area/aspect-ratio sanity filtering and indoor class loading."""

import numpy as np
from stim_core.detector import filter_sanity, is_valid_box, load_class_list
from stim_core.types import Detection


def test_rejects_full_frame_and_watermark_strip():
    shape = (480, 640)  # A_frame = 307,200
    # 0.92 * A_frame -> rejected
    assert is_valid_box(10, 10, 620, 466, shape) is False

    # 18:1 aspect ratio watermark strip -> rejected
    assert is_valid_box(100, 200, 460, 220, shape) is False

    # Sub-pixel / tiny noise (< 0.002 * A_frame) -> rejected
    assert is_valid_box(10, 10, 25, 25, shape) is False

    # Normal chair box -> accepted
    assert is_valid_box(100, 100, 260, 340, shape) is True


def test_filter_sanity_on_detections():
    shape = (100, 100)
    full_mask = np.ones(shape, dtype=np.uint8)
    strip_mask = np.zeros(shape, dtype=np.uint8)
    strip_mask[45:48, 10:70] = 1  # 60x3 => 20:1 aspect ratio
    good_mask = np.zeros(shape, dtype=np.uint8)
    good_mask[20:60, 20:60] = 1

    dets = [
        Detection(1, "car dealership", 0.84, full_mask),
        Detection(2, "vision", 0.84, strip_mask),
        Detection(3, "chair", 0.72, good_mask),
    ]
    kept = filter_sanity(dets, shape)
    assert len(kept) == 1
    assert kept[0].label == "chair"


def test_load_indoor_classes():
    classes = load_class_list("profiles/indoor_classes.txt")
    assert len(classes) >= 60
    assert "chair" in classes
    assert "bottle" in classes
    assert "car dealership" not in classes
