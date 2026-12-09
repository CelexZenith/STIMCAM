"""YOLOE live object detection and tracking with LatestFrameQueue and OpenVINO/PyTorch backend."""

import os
import threading
import cv2
import numpy as np
import torch
from ultralytics import YOLO, YOLOE
from stim_core.config import BaseConfig
from stim_core.profiler import StageProfiler
from stim_core.queues import LatestFrameQueue
from stim_core.types import Detection


def load_class_list(path: str) -> list[str]:
    """Load comma- or newline-separated class names from a text file."""
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    return [c.strip() for c in text.replace("\n", ",").split(",") if c.strip()]


def is_valid_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    frame_shape: tuple[int, int],
    min_area_frac: float = 0.002,
    max_area_frac: float = 0.80,
    max_aspect: float = 12.0,
) -> bool:
    """Reject scene-wide hallucinations, sub-pixel noise, and thin watermark strips."""
    h, w = frame_shape
    frame_area = float(h * w)
    if frame_area <= 0:
        return False
    bw = max(float(x2 - x1), 0.0)
    bh = max(float(y2 - y1), 0.0)
    box_area = bw * bh
    if box_area < min_area_frac * frame_area or box_area > max_area_frac * frame_area:
        return False
    if bw < 1.0 or bh < 1.0:
        return False
    aspect = max(bw / bh, bh / bw)
    return aspect <= max_aspect


def filter_sanity(
    detections: list[Detection],
    frame_shape: tuple[int, int],
) -> list[Detection]:
    """Filter Detection objects by bounding-box area fraction and aspect ratio."""
    kept: list[Detection] = []
    for d in detections:
        ys, xs = np.nonzero(d.mask)
        if len(xs) == 0:
            continue
        x1, x2 = float(xs.min()), float(xs.max()) + 1.0
        y1, y2 = float(ys.min()), float(ys.max()) + 1.0
        if is_valid_box(x1, y1, x2, y2, frame_shape):
            kept.append(d)
    return kept


def pick_device(cfg: BaseConfig | None = None) -> int | str:
    """Select PyTorch or OpenVINO device."""
    if cfg is not None and cfg.backend == "openvino":
        return "intel:gpu" if cfg.device == "xpu" else "cpu"
    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _extract_detections(result, frame_shape: tuple[int, int]) -> list[Detection]:
    """Convert an Ultralytics Result into a list of Detection objects."""
    if result.masks is None or result.boxes is None:
        return []

    h, w = frame_shape
    raw_masks = result.masks.data.cpu().numpy()
    masks: list[np.ndarray] = []
    for m in raw_masks:
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        masks.append((m > 0.5).astype(np.uint8))

    ids = (
        result.boxes.id.int().tolist()
        if result.boxes.id is not None
        else [None] * len(masks)
    )
    return [
        Detection(i, result.names[int(c)], float(p), m)
        for i, c, p, m in zip(ids, result.boxes.cls, result.boxes.conf, masks)
    ]


class Detector:
    """Wraps prompt-free and text-prompted YOLOE segmentation with tracking."""

    def __init__(self, cfg: BaseConfig) -> None:
        self.cfg = cfg
        self.device = pick_device(cfg)
        model_path = self._resolve_model_path(cfg.model)
        is_yoloe = "yoloe" in os.path.basename(cfg.model).lower()
        cls = YOLOE if is_yoloe else YOLO
        self.auto_model = cls(model_path, task="segment")
        self.search_model: YOLOE | None = None
        self.active_classes: list[str] | None = None

        if is_yoloe and "-pf" not in os.path.basename(cfg.model).lower() and cfg.indoor_classes_path:
            indoor = load_class_list(cfg.indoor_classes_path)
            if indoor:
                self.auto_model.set_classes(indoor, self.auto_model.get_text_pe(indoor))

    def _resolve_model_path(self, pt_name: str) -> str:
        if self.cfg.backend == "openvino":
            stem = os.path.splitext(os.path.basename(pt_name))[0]
            ov_dir = os.path.join(self.cfg.openvino_dir, f"{stem}_openvino_model")
            if os.path.isdir(ov_dir):
                return ov_dir
        return pt_name

    def set_search_classes(self, classes: list[str]) -> None:
        """Switch to text-prompted YOLOE model for the given class names."""
        if self.search_model is None:
            self.search_model = YOLOE(self._resolve_model_path(self.cfg.search_model), task="segment")
        self.search_model.set_classes(classes, self.search_model.get_text_pe(classes))
        self.active_classes = list(classes)

    def set_auto_mode(self) -> None:
        """Return to the prompt-free 4,585-class model."""
        self.active_classes = None

    def detect(
        self,
        frame: np.ndarray,
        imgsz: int | None = None,
        conf: float | None = None,
    ) -> list[Detection]:
        """Run tracking segmentation on a BGR frame."""
        model = self.search_model if self.active_classes else self.auto_model
        track_kwargs = {
            "persist": True,
            "retina_masks": True,
            "verbose": False,
            "imgsz": imgsz or self.cfg.imgsz,
            "conf": conf if conf is not None else self.cfg.conf,
            "device": self.device,
        }
        if self.cfg.tracker and os.path.exists(self.cfg.tracker):
            track_kwargs["tracker"] = self.cfg.tracker
        result = model.track(frame, **track_kwargs)[0]
        return filter_sanity(_extract_detections(result, frame.shape[:2]), frame.shape[:2])


class AsyncDetector:
    """Runs Detector in a background thread via LatestFrameQueue (capacity=1)."""

    def __init__(self, cfg: BaseConfig, profiler: StageProfiler | None = None) -> None:
        self._detector = Detector(cfg)
        self._profiler = profiler
        self._model_lock = threading.Lock()
        self._out_lock = threading.Lock()
        self._queue: LatestFrameQueue[tuple[np.ndarray, int, float]] = LatestFrameQueue()
        self._latest: list[Detection] = []
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @property
    def dropped_count(self) -> int:
        return self._queue.dropped_count

    def _loop(self) -> None:
        while self._running:
            item = self._queue.pop(timeout=0.02)
            if item is None:
                continue
            frame, imgsz, conf = item
            with self._model_lock:
                if self._profiler is not None:
                    with self._profiler.track("detect"):
                        dets = self._detector.detect(frame, imgsz=imgsz, conf=conf)
                else:
                    dets = self._detector.detect(frame, imgsz=imgsz, conf=conf)
            with self._out_lock:
                self._latest = dets

    def submit(self, frame: np.ndarray, imgsz: int, conf: float) -> None:
        """Queue the latest frame for inference, overwriting any unstarted frame."""
        self._queue.push((frame, imgsz, conf))

    def latest(self) -> list[Detection]:
        """Return the most recent completed detections."""
        with self._out_lock:
            return list(self._latest)

    def set_search_classes(self, classes: list[str]) -> None:
        """Switch to text-prompted search classes."""
        with self._model_lock:
            self._detector.set_search_classes(classes)

    def set_auto_mode(self) -> None:
        """Return to automatic prompt-free mode."""
        with self._model_lock:
            self._detector.set_auto_mode()

    def close(self) -> None:
        """Stop the background inference thread."""
        self._running = False
        self._thread.join(timeout=2.0)
