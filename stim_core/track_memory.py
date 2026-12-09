"""Track hysteresis state machine, optical-flow coasting, and confidence-weighted label voting."""

from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
import cv2
import numpy as np
from stim_core.types import Detection


class TrackState(Enum):
    """Lifecycle states for a tracked object."""

    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    COASTING = "coasting"
    EXPIRED = "expired"


@dataclass
class TrackEntry:
    """Internal per-track state, label history, and optical-flow anchors."""

    track_id: int
    state: TrackState
    consecutive_hits: int
    misses: int
    last_det: Detection
    history: deque[tuple[str, float]] = field(default_factory=lambda: deque(maxlen=10))
    pts: np.ndarray | None = None
    alpha: float = 1.0


def _sample_corners(gray: np.ndarray, mask: np.ndarray, max_corners: int = 12) -> np.ndarray | None:
    """Sample Shi-Tomasi corners inside mask, falling back to mask centroid."""
    pts = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_corners,
        qualityLevel=0.05,
        minDistance=6,
        mask=(mask > 0).astype(np.uint8),
    )
    if pts is not None and len(pts) > 0:
        return pts.astype(np.float32)

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return np.array([[[float(xs.mean()), float(ys.mean())]]], dtype=np.float32)


def _voted_label(history: deque[tuple[str, float]], fallback: str) -> str:
    """Return class label maximizing summed confidence across recent history."""
    if not history:
        return fallback
    scores: dict[str, float] = defaultdict(float)
    for lbl, conf in history:
        scores[lbl] += float(conf)
    return max(scores.items(), key=lambda kv: kv[1])[0]


class TrackMemory:
    """Decouples raw detector output from rendered tracks with hysteresis and coasting."""

    def __init__(
        self,
        confirm_thresh: float = 0.35,
        keep_thresh: float = 0.15,
        n_confirm: int = 2,
        k_coast: int = 10,
        vote_window: int = 10,
    ) -> None:
        self.confirm_thresh = confirm_thresh
        self.keep_thresh = keep_thresh
        self.n_confirm = n_confirm
        self.k_coast = k_coast
        self.vote_window = vote_window
        self._tracks: dict[int, TrackEntry] = {}
        self._prev_gray: np.ndarray | None = None
        self._next_anon_id = -1

    def prewarp_gyro(self, H: np.ndarray) -> None:
        """Pre-warp active track masks and flow anchors via pure-rotation homography H."""
        for entry in self._tracks.values():
            if entry.state == TrackState.EXPIRED:
                continue
            h, w = entry.last_det.mask.shape[:2]
            warped_mask = cv2.warpPerspective(
                entry.last_det.mask, H.astype(np.float64), (w, h), flags=cv2.INTER_NEAREST
            )
            entry.last_det = Detection(
                track_id=entry.last_det.track_id,
                label=entry.last_det.label,
                confidence=entry.last_det.confidence,
                mask=warped_mask,
                alpha=entry.last_det.alpha,
            )
            if entry.pts is not None and len(entry.pts) > 0:
                pts_2d = entry.pts.reshape(-1, 1, 2).astype(np.float32)
                entry.pts = cv2.perspectiveTransform(pts_2d, H.astype(np.float64))

    def _shift_entry_flow(self, entry: TrackEntry, prev_gray: np.ndarray, gray: np.ndarray) -> None:
        if entry.pts is None or len(entry.pts) == 0:
            return
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, entry.pts, None)
        if next_pts is None or status is None:
            return
        valid = status[:, 0] == 1
        if not np.any(valid):
            return
        deltas = next_pts[valid, 0, :] - entry.pts[valid, 0, :]
        dx = float(np.median(deltas[:, 0]))
        dy = float(np.median(deltas[:, 1]))
        entry.pts = next_pts[valid].reshape(-1, 1, 2)

        if abs(dx) >= 0.5 or abs(dy) >= 0.5:
            h, w = gray.shape[:2]
            mat = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv2.warpAffine(entry.last_det.mask, mat, (w, h), flags=cv2.INTER_NEAREST)
            entry.last_det = Detection(
                track_id=entry.last_det.track_id,
                label=entry.last_det.label,
                confidence=entry.last_det.confidence,
                mask=shifted,
                alpha=entry.alpha,
            )

    def update(self, frame_bgr: np.ndarray, raw_detections: list[Detection]) -> list[Detection]:
        """Ingest a new detector output for frame_bgr and return stabilized tracks."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        seen_ids: set[int] = set()

        for det in raw_detections:
            tid = det.track_id
            if tid is None:
                tid = self._next_anon_id
                self._next_anon_id -= 1
                det = Detection(tid, det.label, det.confidence, det.mask, alpha=1.0)

            seen_ids.add(tid)
            entry = self._tracks.get(tid)

            if entry is None:
                if det.confidence < self.confirm_thresh:
                    continue
                hist: deque[tuple[str, float]] = deque(maxlen=self.vote_window)
                hist.append((det.label, det.confidence))
                pts = _sample_corners(gray, det.mask)
                state = TrackState.CONFIRMED if self.n_confirm <= 1 else TrackState.TENTATIVE
                self._tracks[tid] = TrackEntry(
                    track_id=tid,
                    state=state,
                    consecutive_hits=1,
                    misses=0,
                    last_det=det,
                    history=hist,
                    pts=pts,
                    alpha=1.0,
                )
            else:
                if det.confidence < self.keep_thresh:
                    seen_ids.discard(tid)
                    continue
                entry.misses = 0
                entry.consecutive_hits += 1
                entry.history.append((det.label, det.confidence))
                entry.last_det = det
                entry.pts = _sample_corners(gray, det.mask)
                entry.alpha = 1.0
                if entry.state == TrackState.COASTING:
                    entry.state = TrackState.CONFIRMED
                elif entry.state == TrackState.TENTATIVE and entry.consecutive_hits >= self.n_confirm:
                    entry.state = TrackState.CONFIRMED

        # Age unmatched tracks into COASTING -> EXPIRED
        expired_ids: list[int] = []
        for tid, entry in self._tracks.items():
            if tid in seen_ids:
                continue
            if entry.state == TrackState.TENTATIVE:
                expired_ids.append(tid)
                continue

            entry.misses += 1
            if entry.misses > self.k_coast:
                entry.state = TrackState.EXPIRED
                expired_ids.append(tid)
            else:
                entry.state = TrackState.COASTING
                entry.alpha = max(0.0, 1.0 - (entry.misses / float(self.k_coast)))
                if self._prev_gray is not None:
                    self._shift_entry_flow(entry, self._prev_gray, gray)

        for tid in expired_ids:
            self._tracks.pop(tid, None)

        self._prev_gray = gray
        return self._emit()

    def step_between(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Propagate CONFIRMED/COASTING tracks on intermediate frames via optical flow."""
        if not self._tracks or self._prev_gray is None:
            return self._emit()
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        for entry in self._tracks.values():
            if entry.state in (TrackState.CONFIRMED, TrackState.COASTING):
                self._shift_entry_flow(entry, self._prev_gray, gray)
        self._prev_gray = gray
        return self._emit()

    def _emit(self) -> list[Detection]:
        out: list[Detection] = []
        for entry in self._tracks.values():
            if entry.state not in (TrackState.CONFIRMED, TrackState.COASTING):
                continue
            label = _voted_label(entry.history, entry.last_det.label)
            out.append(
                Detection(
                    track_id=entry.track_id,
                    label=label,
                    confidence=entry.last_det.confidence,
                    mask=entry.last_det.mask,
                    alpha=entry.alpha,
                )
            )
        return out

    def get_state(self, track_id: int) -> TrackState | None:
        entry = self._tracks.get(track_id)
        return entry.state if entry is not None else None
