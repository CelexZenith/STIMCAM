"""Shared configuration and TOML profile loader."""

from dataclasses import dataclass, fields
import os
import tomllib


@dataclass
class BaseConfig:
    """Shared settings across STIM applications."""

    camera_index: int | str = 0
    width: int = 640
    height: int = 480
    window_name: str = "STIM Camera"

    # Models
    model: str = "yoloe-26s-seg.pt"
    search_model: str = "yoloe-26s-seg.pt"
    sam_model: str = "sam2.1_b.pt"
    depth_model: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    face_landmarker_model: str = "models/face_landmarker.task"
    intrinsics_path: str = "camera_intrinsics.json"
    indoor_classes_path: str = "profiles/indoor_classes.txt"
    tracker: str = "configs/botsort_handheld.yaml"

    # Backend & threading
    backend: str = "torch"  # "torch" or "openvino"
    device: str = "cpu"     # "cpu" or "xpu"
    openvino_dir: str = "models/openvino"
    detector_threads: int = 4
    depth_threads: int = 2
    opencv_threads: int = 2

    # Inference
    imgsz: int = 480
    hires_imgsz: int = 1280
    conf: float = 0.25
    conf_step: float = 0.05
    depth_long_edge: int = 384

    # Geometry & rendering
    mesh_spacing: int = 40
    scan_spacing: int = 16
    scan_bend: int = 60
    min_contour_area: int = 40
    distance_scale: float = 8.0

    # Snapshot tiling & NMS
    tile_size: int = 640
    tile_overlap: float = 0.2
    nms_iou: float = 0.5

    # 3D Export
    scans_dir: str = "scans"
    export_step: int = 4
    export_relief: float = 0.35

    # Output
    captures_dir: str = "captures"


def load_config(profile_path: str | None = None) -> BaseConfig:
    """Create a BaseConfig, optionally overriding fields from a TOML profile."""
    cfg = BaseConfig()
    if not profile_path or not os.path.exists(profile_path):
        return cfg

    with open(profile_path, "rb") as f:
        data = tomllib.load(f)

    valid = {fld.name for fld in fields(BaseConfig)}
    for key, val in data.items():
        if key in valid:
            setattr(cfg, key, val)
    return cfg
