"""Unit tests for TrackMemory hysteresis, optical-flow coasting, and label voting."""

import numpy as np
from stim_core.track_memory import TrackMemory, TrackState
from stim_core.types import Detection


def _make_det(track_id: int, label: str, conf: float, x0: int = 40, y0: int = 40) -> Detection:
    mask = np.zeros((160, 160), dtype=np.uint8)
    mask[y0 : y0 + 50, x0 : x0 + 50] = 1
    return Detection(track_id=track_id, label=label, confidence=conf, mask=mask)


def test_single_frame_ghost_never_confirmed():
    frame = np.full((160, 160, 3), 80, dtype=np.uint8)
    tm = TrackMemory(confirm_thresh=0.35, n_confirm=2)

    out1 = tm.update(frame, [_make_det(1, "chair", 0.40)])
    assert out1 == []
    assert tm.get_state(1) == TrackState.TENTATIVE

    out2 = tm.update(frame, [])
    assert out2 == []
    assert tm.get_state(1) is None


def test_confirmed_track_coasts_and_recovers_without_flickering():
    frame = np.full((160, 160, 3), 80, dtype=np.uint8)
    tm = TrackMemory(confirm_thresh=0.35, keep_thresh=0.15, n_confirm=2, k_coast=10)

    # Confirm over 2 frames
    tm.update(frame, [_make_det(7, "chair", 0.70)])
    out = tm.update(frame, [_make_det(7, "chair", 0.75)])
    assert len(out) == 1
    assert out[0].track_id == 7
    assert out[0].alpha == 1.0
    assert tm.get_state(7) == TrackState.CONFIRMED

    # Miss for 5 frames -> coasts with decaying alpha
    for miss in range(1, 6):
        coasting = tm.update(frame, [])
        assert len(coasting) == 1
        assert coasting[0].track_id == 7
        assert tm.get_state(7) == TrackState.COASTING
        assert abs(coasting[0].alpha - (1.0 - miss / 10.0)) < 1e-6

    # Recover on frame 6
    recovered = tm.update(frame, [_make_det(7, "chair", 0.65)])
    assert len(recovered) == 1
    assert recovered[0].track_id == 7
    assert recovered[0].alpha == 1.0
    assert tm.get_state(7) == TrackState.CONFIRMED


def test_label_majority_voting_suppresses_misclassification():
    frame = np.full((160, 160, 3), 80, dtype=np.uint8)
    tm = TrackMemory(confirm_thresh=0.35, n_confirm=2, vote_window=10)

    for _ in range(8):
        out = tm.update(frame, [_make_det(3, "chair", 0.80)])
    for _ in range(2):
        out = tm.update(frame, [_make_det(3, "arcade machine", 0.52)])

    assert len(out) == 1
    assert out[0].label == "chair"
