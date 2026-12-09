"""Single-rectangle CAD geometry: oriented minAreaRect and corner brackets."""

import cv2
import numpy as np


def oriented_rect(
    mask: np.ndarray,
    min_area: int = 40,
) -> tuple[np.ndarray, tuple[float, float], tuple[float, float], float] | None:
    """Return (4x2 int box points, center, (w, h), angle) for the tightest rotated rect."""
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not valid:
        return None

    pts = np.vstack(valid)
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect).astype(np.int32)
    center, size, angle = rect
    return box, (float(center[0]), float(center[1])), (float(size[0]), float(size[1])), float(angle)


def cad_brackets(
    x: int,
    y: int,
    w: int,
    h: int,
    frac: float = 0.2,
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Generate CAD corner L-brackets and midpoint tick segments for a bounding box."""
    lx = max(int(w * frac), 8)
    ly = max(int(h * frac), 8)
    x2, y2 = x + w, y + h
    mx, my = x + w // 2, y + h // 2
    tick = 4

    return [
        ((x, y), (x + lx, y)),
        ((x, y), (x, y + ly)),
        ((x2, y), (x2 - lx, y)),
        ((x2, y), (x2, y + ly)),
        ((x, y2), (x + lx, y2)),
        ((x, y2), (x, y2 - ly)),
        ((x2, y2), (x2 - lx, y2)),
        ((x2, y2), (x2, y2 - ly)),
        ((mx, y - tick), (mx, y + tick)),
        ((mx, y2 - tick), (mx, y2 + tick)),
        ((x - tick, my), (x + tick, my)),
        ((x2 - tick, my), (x2 + tick, my)),
    ]
