"""Purple depth-warped wireframe grid and animated scan bar (Mode A)."""

import time
import cv2
import numpy as np

PURPLE = (255, 130, 175)
BAR_HIGHLIGHT = (255, 220, 240)


def scan(
    frame: np.ndarray,
    mask: np.ndarray,
    nearness: np.ndarray,
    spacing: int = 16,
    bend: int = 60,
    now: float | None = None,
) -> np.ndarray:
    """Draw a glowing purple depth-warped grid and scan bar clipped to mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return frame

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1

    m = mask[y0:y1, x0:x1].astype(bool)
    d_roi = nearness[y0:y1, x0:x1]
    lo, hi = float(d_roi[m].min()), float(d_roi[m].max())
    d = cv2.GaussianBlur((d_roi - lo) / (hi - lo + 1e-6), (9, 9), 0)

    gy, gx = np.ogrid[y0:y1, x0:x1]
    grid = ((gx + bend * d) % spacing < 1.3) | ((gy + bend * d) % spacing < 1.3)

    t = time.time() if now is None else now
    span = max(x1 - x0 - 1, 1)
    bar = x0 + ((t * 0.4) % 1.0) * span

    roi_frame = frame[y0:y1, x0:x1]
    lines = np.zeros_like(roi_frame)
    lines[m & grid & (gx < bar)] = PURPLE

    out_roi = cv2.add(roi_frame, cv2.GaussianBlur(lines, (0, 0), 3))
    out_roi[lines.any(axis=2)] = PURPLE
    out_roi[m & (np.abs(gx - bar) < 2)] = BAR_HIGHLIGHT

    out = frame.copy()
    out[y0:y1, x0:x1] = out_roi
    return out


def scan_all(
    frame: np.ndarray,
    masks: list[np.ndarray],
    nearness: np.ndarray | None,
    spacing: int = 16,
    bend: int = 60,
    now: float | None = None,
) -> np.ndarray:
    """Apply the purple live-wrap scanner across all detected object masks."""
    if not masks or nearness is None:
        return frame
    out = frame
    for m in masks:
        out = scan(out, m, nearness, spacing=spacing, bend=bend, now=now)
    return out
