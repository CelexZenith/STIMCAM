"""Canonical 3D object orientation (Orient Anything Small / V2 + async worker)."""

from dataclasses import dataclass
import math
import queue
import threading
import cv2
import numpy as np

SYMMETRIC_LABELS = frozenset(
    {"bottle", "cup", "mug", "vase", "glass", "can", "jar", "bowl", "lamp", "cylinder"}
)


@dataclass
class Orientation3D:
    """Canonical 3D orientation in camera coordinates."""

    azimuth_deg: float
    polar_deg: float
    roll_deg: float
    front_vector: np.ndarray  # (3,) unit vector pointing out of object front face
    axes_matrix: np.ndarray   # (3, 3) columns = local (X_right, Y_up, Z_front)
    is_symmetric: bool = False
    confidence: float = 1.0


def angles_to_orientation(
    azimuth_deg: float,
    polar_deg: float,
    roll_deg: float,
    is_symmetric: bool = False,
    confidence: float = 1.0,
) -> Orientation3D:
    """Convert (azimuth, polar, roll) in degrees to a canonical 3D basis and front vector."""
    az = math.radians(azimuth_deg)
    pol = math.radians(polar_deg)
    rl = math.radians(roll_deg)

    # Front vector in camera coordinates (X right, Y down, Z forward)
    # Azimuth 0 = facing camera (-Z), +90 = facing right (+X)
    fx = math.sin(az) * math.cos(pol)
    fy = -math.sin(pol)
    fz = -math.cos(az) * math.cos(pol)
    front = np.array([fx, fy, fz], dtype=np.float64)
    front /= max(float(np.linalg.norm(front)), 1e-9)

    up_ref = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    right = np.cross(up_ref, front)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= np.linalg.norm(right)
    up = np.cross(front, right)
    up /= max(float(np.linalg.norm(up)), 1e-9)

    if abs(rl) > 1e-6:
        c, s = math.cos(rl), math.sin(rl)
        right_r = c * right + s * up
        up_r = -s * right + c * up
        right, up = right_r, up_r

    axes = np.column_stack([right, up, front])
    return Orientation3D(
        azimuth_deg=float(azimuth_deg),
        polar_deg=float(polar_deg),
        roll_deg=float(roll_deg),
        front_vector=front,
        axes_matrix=axes,
        is_symmetric=is_symmetric,
        confidence=float(confidence),
    )


def estimate_geometric_orientation(
    crop_bgr: np.ndarray,
    label: str = "",
) -> Orientation3D:
    """Fast local heuristic orientation when neural Orient Anything weights are unavailable."""
    lbl = label.strip().lower()
    is_sym = any(k in lbl for k in SYMMETRIC_LABELS)
    h, w = crop_bgr.shape[:2]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    # Slight asymmetry cue from horizontal gradient energy
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    left_e = float(np.abs(gx[:, : max(1, w // 2)]).mean())
    right_e = float(np.abs(gx[:, max(1, w // 2) :]).mean())
    az = float(np.clip((right_e - left_e) * 1.5, -25.0, 25.0)) if not is_sym else 0.0
    return angles_to_orientation(
        azimuth_deg=az,
        polar_deg=0.0,
        roll_deg=0.0,
        is_symmetric=is_sym,
        confidence=0.45,
    )


class OrientAnythingWorker:
    """Async per-track canonical 3D orientation worker (Orient Anything Small / V2)."""

    def __init__(
        self,
        model_id: str = "Viglong/Orient-Anything-Small",
        use_neural: bool = False,
    ) -> None:
        self.model_id = model_id
        self.use_neural = use_neural
        self._model = None
        self._processor = None
        self._lock = threading.Lock()
        self._results: dict[int, Orientation3D] = {}
        self._queue: queue.Queue[tuple[int, np.ndarray, str]] = queue.Queue(maxsize=16)
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _try_load_neural(self) -> bool:
        if not self.use_neural or self._model is not None:
            return self._model is not None
        try:
            from transformers import AutoImageProcessor, AutoModel

            self._processor = AutoImageProcessor.from_pretrained(self.model_id)
            self._model = AutoModel.from_pretrained(self.model_id, trust_remote_code=True)
            self._model.eval()
            return True
        except Exception:
            self.use_neural = False
            return False

    def _infer(self, crop_bgr: np.ndarray, label: str) -> Orientation3D:
        if self._try_load_neural():
            try:
                import torch
                from PIL import Image

                rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                inputs = self._processor(images=Image.fromarray(rgb), return_tensors="pt")
                with torch.no_grad():
                    out = self._model(**inputs)
                if hasattr(out, "logits") and out.logits.shape[-1] >= 3:
                    vals = out.logits.squeeze().cpu().numpy()
                    is_sym = any(k in label.lower() for k in SYMMETRIC_LABELS)
                    return angles_to_orientation(
                        float(vals[0]), float(vals[1]), float(vals[2]), is_symmetric=is_sym, confidence=0.85
                    )
            except Exception:
                pass
        return estimate_geometric_orientation(crop_bgr, label=label)

    def _loop(self) -> None:
        while self._running:
            try:
                track_id, crop_bgr, label = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            res = self._infer(crop_bgr, label)
            with self._lock:
                self._results[track_id] = res

    def submit_if_new(self, track_id: int, crop_bgr: np.ndarray, label: str = "") -> None:
        """Queue orientation estimation once per newly confirmed track_id."""
        with self._lock:
            if track_id in self._results:
                return
        try:
            self._queue.put_nowait((track_id, crop_bgr.copy(), label))
        except queue.Full:
            pass

    def get(self, track_id: int) -> Orientation3D | None:
        """Return cached Orientation3D for track_id if ready."""
        with self._lock:
            return self._results.get(track_id)

    def close(self) -> None:
        """Stop the background worker."""
        self._running = False
