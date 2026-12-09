"""Deterministic replay regression tests for jitter, queue bounds, and render latency."""

import time
import numpy as np
from apps.rect_camera.rect_geometry import oriented_rect
from apps.rect_camera.renderer import draw as draw_rect
from stim_core.filters import TrackFilter
from stim_core.profiler import StageProfiler
from stim_core.queues import LatestFrameQueue
from stim_core.sources import ImageSequenceSource
from stim_core.types import Detection


def test_static_scene_replay_jitter_and_latency(tmp_path):
    import cv2

    # Create a deterministic 30-frame static image sequence with synthetic jittered masks
    img_dir = tmp_path / "clip"
    img_dir.mkdir()
    frame = np.full((240, 320, 3), 80, dtype=np.uint8)
    for i in range(30):
        cv2.imwrite(str(img_dir / f"frame_{i:03d}.png"), frame)

    src = ImageSequenceSource(str(img_dir), loop=False)
    rng = np.random.default_rng(99)
    tf = TrackFilter(min_cutoff=1.0, beta=0.007)
    profiler = StageProfiler()

    centers_x, centers_y, angles = [], [], []
    idx = 0
    while True:
        pkt = src.read()
        if pkt is None:
            break
        # Simulate noisy segmentation mask (+/- 2 px jitter + 90-deg square flip)
        dx = int(round(rng.normal(0.0, 1.5)))
        dy = int(round(rng.normal(0.0, 1.5)))
        mask = np.zeros((240, 320), dtype=np.uint8)
        mask[80 + dy : 140 + dy, 120 + dx : 180 + dx] = 1
        det = Detection(track_id=1, label="box", confidence=0.95, mask=mask)

        with profiler.track("render"):
            orient = oriented_rect(mask)
            assert orient is not None
            _, (cx, cy), (rw, rh), ang = orient
            fcx, fcy, _, _, fang, _ = tf.update(idx / 30.0, cx, cy, rw, rh, ang, 1.2)
            _ = draw_rect(pkt.frame, [det], mode="axis")

        if idx >= 5:
            centers_x.append(fcx)
            centers_y.append(fcy)
            angles.append(fang)
        idx += 1

    src.close()
    assert idx == 30
    assert np.std(centers_x) < 1.5
    assert np.std(centers_y) < 1.5
    assert np.std(angles) < 0.5

    _, p95 = profiler.percentiles_ms("render")
    assert p95 < 33.0


def test_latest_frame_queue_bounded_overwrite():
    q: LatestFrameQueue[int] = LatestFrameQueue()
    for i in range(10):
        q.push(i)
    assert q.dropped_count == 9
    assert q.pop(timeout=0.01) == 9
    assert q.pop(timeout=0.01) is None
