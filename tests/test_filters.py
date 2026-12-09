"""Unit tests for OneEuroFilter and 90-degree AngleUnwrapper."""

import numpy as np
from stim_core.filters import AngleUnwrapper, OneEuroFilter, TrackFilter


def test_angle_unwrapper_eliminates_90deg_jumps():
    unwrapper = AngleUnwrapper()
    # Simulate a square box oscillating around 0 / -90 degrees
    raw_angles = [-89.0, 0.5, -89.5, 1.0, -88.8, 0.2]
    unwrapped_vals = []
    swaps = []
    for a in raw_angles:
        ua, sw = unwrapper.unwrap(a)
        unwrapper.commit(ua)
        unwrapped_vals.append(ua)
        swaps.append(sw)

    diffs = np.abs(np.diff(unwrapped_vals))
    assert np.all(diffs < 5.0), f"Unexpected angle jumps: {unwrapped_vals}"
    assert any(swaps)


def test_one_euro_filter_suppresses_static_noise_and_tracks_step():
    rng = np.random.default_rng(123)
    flt = OneEuroFilter(min_cutoff=0.5, beta=0.007, d_cutoff=1.0)

    # Static signal with Gaussian noise sigma=3.0 px at 30 Hz
    noisy = 100.0 + rng.normal(0.0, 3.0, size=300)
    out = [flt(float(x), i / 30.0) for i, x in enumerate(noisy)]
    assert np.std(out[30:]) < 0.8

    # Step jump to 200.0 must be tracked within 5 frames (close to target)
    t0 = 300 / 30.0
    for k in range(1, 6):
        val = flt(200.0, t0 + k / 30.0)
    assert val > 180.0


def test_track_filter_combined():
    tf = TrackFilter()
    cx, cy, w, h, ang, dist = tf.update(0.0, 100.0, 100.0, 40.0, 80.0, -89.0, 1.5)
    cx2, cy2, w2, h2, ang2, dist2 = tf.update(0.033, 101.0, 100.0, 80.0, 40.0, 1.0, 1.5)
    # 90-deg flip should swap w/h back near 40/80 and keep angle smooth
    assert abs(ang2 - ang) < 5.0
    assert w2 < h2
    assert dist2 is not None and abs(dist2 - 1.5) < 0.1
