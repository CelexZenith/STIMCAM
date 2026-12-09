"""Shared data types for STIM."""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class Detection:
    """Single detected and segmented object."""

    track_id: int | None
    label: str
    confidence: float
    mask: np.ndarray  # uint8, same height and width as the frame
    alpha: float = 1.0


@dataclass
class FramePacket:
    """Timestamped frame from a FrameSource."""

    frame: np.ndarray
    timestamp_ns: int
    index: int


@dataclass
class TrackedObject:
    """Temporally filtered object state."""

    track_id: int
    label: str
    confidence: float
    cx: float
    cy: float
    width: float
    height: float
    angle: float
    distance_m: float | None = None


@dataclass
class OBB3D:
    """3D oriented bounding box in camera coordinates (meters)."""

    corners_3d: np.ndarray  # (8, 3) float64
    extents_cm: tuple[float, float, float]  # (W, H, D) in cm
    center_3d: np.ndarray  # (3,) float64
    distance_m: float
    edges: list[tuple[int, int]] = field(
        default_factory=lambda: [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
    )
