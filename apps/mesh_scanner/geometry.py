"""Contour extraction and 2D Delaunay mesh generation."""

import cv2
import numpy as np


def contours_of(mask: np.ndarray, min_area: int = 40) -> list[np.ndarray]:
    """Extract contours from a binary uint8 mask, filtering out tiny fragments."""
    binary = (mask > 0).astype(np.uint8)
    found, _ = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    return [c for c in found if cv2.contourArea(c) >= min_area]


def mesh_triangles(
    mask: np.ndarray,
    contours: list[np.ndarray],
    spacing: int = 28,
) -> list[np.ndarray]:
    """Build a 2D Delaunay triangle mesh inside the mask from edge and grid points."""
    if not contours:
        return []

    x, y, w, h = cv2.boundingRect(np.vstack(contours))
    if w <= 0 or h <= 0:
        return []

    points: set[tuple[int, int]] = set()
    step = max(spacing // 2, 4)
    for c in contours:
        for px, py in c[::step, 0]:
            points.add((int(px), int(py)))

    mask_h, mask_w = mask.shape[:2]
    start_y = (y // spacing) * spacing
    start_x = (x // spacing) * spacing
    for gy in range(start_y, min(y + h, mask_h), spacing):
        for gx in range(start_x, min(x + w, mask_w), spacing):
            if gy >= y and gx >= x and mask[gy, gx]:
                points.add((gx, gy))

    if len(points) < 3:
        return []

    sub = cv2.Subdiv2D((x, y, w + 1, h + 1))
    for px, py in points:
        sub.insert((float(px), float(py)))

    triangles: list[np.ndarray] = []
    for t in sub.getTriangleList():
        tri = t.reshape(3, 2).astype(int)
        if (
            np.any(tri[:, 0] < x)
            or np.any(tri[:, 0] > x + w)
            or np.any(tri[:, 1] < y)
            or np.any(tri[:, 1] > y + h)
        ):
            continue
        cx, cy = tri.mean(axis=0).astype(int)
        if 0 <= cy < mask_h and 0 <= cx < mask_w and mask[cy, cx]:
            triangles.append(tri)

    return triangles
