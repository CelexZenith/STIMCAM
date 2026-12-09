"""Snapshot mode: tiled detection, NMS merging, and SAM 2.1 mask refinement."""

import cv2
import numpy as np
from ultralytics import SAM, YOLOE
from stim_core.config import BaseConfig
from stim_core.detector import pick_device
from stim_core.types import Detection


def compute_tiles(
    width: int,
    height: int,
    tile_size: int = 640,
    overlap: float = 0.2,
) -> list[tuple[int, int, int, int]]:
    """Compute overlapping (x1, y1, x2, y2) tile rectangles covering width x height."""
    if width <= 0 or height <= 0:
        return []
    if width <= tile_size and height <= tile_size:
        return [(0, 0, width, height)]

    step = max(int(tile_size * (1.0 - overlap)), 1)

    def _axis_starts(total: int) -> list[int]:
        if total <= tile_size:
            return [0]
        starts = list(range(0, total - tile_size + 1, step))
        last = total - tile_size
        if not starts or starts[-1] != last:
            starts.append(last)
        return starts

    xs = _axis_starts(width)
    ys = _axis_starts(height)
    tiles: list[tuple[int, int, int, int]] = []
    for y1 in ys:
        y2 = min(y1 + tile_size, height)
        for x1 in xs:
            x2 = min(x1 + tile_size, width)
            tiles.append((x1, y1, x2, y2))
    return tiles


def shift_boxes(boxes_xyxy: np.ndarray, offset_x: int, offset_y: int) -> np.ndarray:
    """Translate [x1, y1, x2, y2] boxes by (offset_x, offset_y)."""
    if len(boxes_xyxy) == 0:
        return boxes_xyxy.copy()
    shifted = boxes_xyxy.astype(np.float32).copy()
    shifted[:, [0, 2]] += offset_x
    shifted[:, [1, 3]] += offset_y
    return shifted


def nms_boxes(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    conf_thresh: float,
    iou_thresh: float = 0.5,
) -> list[int]:
    """Run OpenCV NMS on [x1, y1, x2, y2] boxes and return surviving indices."""
    if len(boxes_xyxy) == 0:
        return []

    xywh = np.column_stack([
        boxes_xyxy[:, 0],
        boxes_xyxy[:, 1],
        boxes_xyxy[:, 2] - boxes_xyxy[:, 0],
        boxes_xyxy[:, 3] - boxes_xyxy[:, 1],
    ]).tolist()
    indices = cv2.dnn.NMSBoxes(xywh, scores.tolist(), conf_thresh, iou_thresh)
    if len(indices) == 0:
        return []
    return [int(i) for i in np.asarray(indices).flatten()]


class SnapshotRefiner:
    """Runs tiled YOLOE predict() + NMS + SAM 2.1 refinement on a frozen frame."""

    def __init__(self, cfg: BaseConfig) -> None:
        self.cfg = cfg
        self.device = pick_device(cfg)
        self._auto_model: YOLOE | None = None
        self._search_model: YOLOE | None = None
        self._sam: SAM | None = None

    def _get_detector(self, search_classes: list[str] | None) -> YOLOE:
        if search_classes:
            if self._search_model is None:
                self._search_model = YOLOE(self.cfg.search_model)
            self._search_model.set_classes(
                search_classes, self._search_model.get_text_pe(search_classes)
            )
            return self._search_model
        if self._auto_model is None:
            self._auto_model = YOLOE(self.cfg.model)
        return self._auto_model

    def _get_sam(self) -> SAM:
        if self._sam is None:
            self._sam = SAM(self.cfg.sam_model)
        return self._sam

    def _collect_boxes(
        self,
        model: YOLOE,
        image: np.ndarray,
        imgsz: int,
        conf: float,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> tuple[list[np.ndarray], list[float], list[str]]:
        r = model.predict(
            image,
            verbose=False,
            imgsz=imgsz,
            conf=conf,
            device=self.device,
        )[0]
        if r.boxes is None or len(r.boxes) == 0:
            return [], [], []

        xyxy = shift_boxes(r.boxes.xyxy.cpu().numpy(), offset_x, offset_y)
        scores = r.boxes.conf.cpu().numpy().tolist()
        labels = [r.names[int(c)] for c in r.boxes.cls]
        return list(xyxy), scores, labels

    def run(
        self,
        frame: np.ndarray,
        conf: float,
        search_classes: list[str] | None = None,
    ) -> list[Detection]:
        """Detect on full frame + tiles, merge via NMS, and refine masks with SAM 2.1."""
        model = self._get_detector(search_classes)
        h, w = frame.shape[:2]

        all_boxes: list[np.ndarray] = []
        all_scores: list[float] = []
        all_labels: list[str] = []

        b, s, l = self._collect_boxes(model, frame, self.cfg.hires_imgsz, conf)
        all_boxes.extend(b)
        all_scores.extend(s)
        all_labels.extend(l)

        tiles = compute_tiles(w, h, self.cfg.tile_size, self.cfg.tile_overlap)
        if len(tiles) > 1:
            for x1, y1, x2, y2 in tiles:
                crop = frame[y1:y2, x1:x2]
                tb, ts, tl = self._collect_boxes(
                    model, crop, self.cfg.tile_size, conf, offset_x=x1, offset_y=y1
                )
                all_boxes.extend(tb)
                all_scores.extend(ts)
                all_labels.extend(tl)

        if not all_boxes:
            return []

        boxes_arr = np.vstack(all_boxes)
        scores_arr = np.asarray(all_scores, dtype=np.float32)
        keep = nms_boxes(boxes_arr, scores_arr, conf, self.cfg.nms_iou)
        if not keep:
            return []

        surviving_boxes = boxes_arr[keep]
        surviving_scores = [all_scores[i] for i in keep]
        surviving_labels = [all_labels[i] for i in keep]

        sam = self._get_sam()
        sam_result = sam(
            frame,
            bboxes=surviving_boxes.tolist(),
            verbose=False,
            device=self.device,
        )[0]
        if sam_result.masks is None:
            return []

        raw_masks = sam_result.masks.data.cpu().numpy()
        detections: list[Detection] = []
        for idx, (label, score, m) in enumerate(
            zip(surviving_labels, surviving_scores, raw_masks)
        ):
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            detections.append(
                Detection(
                    track_id=idx,
                    label=label,
                    confidence=float(score),
                    mask=(m > 0.5).astype(np.uint8),
                )
            )
        return detections
