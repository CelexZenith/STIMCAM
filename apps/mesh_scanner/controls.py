"""Keyboard controls and application state for 3D Mesh Scanner."""

from dataclasses import dataclass, field
from stim_core.config import BaseConfig

DRAW_MODES = ("both", "outline", "mesh", "scan")


@dataclass
class AppState:
    """Mutable runtime state controlled by keyboard shortcuts."""

    running: bool = True
    draw_mode_idx: int = 0
    hires: bool = False
    face_mesh: bool = False
    show_profiler: bool = False
    snapshot_active: bool = False
    snapshot_frame: object = None
    snapshot_detections: list = field(default_factory=list)
    snapshot_depth: object = None
    view_3d: bool = False
    yaw: float = 0.35
    pitch: float = -0.15
    zoom: float = 1.0
    conf: float = 0.25
    scan_spacing: int = 16
    mesh_spacing: int = 40

    # Search mode state
    typing_search: bool = False
    search_buffer: str = ""
    search_classes: list[str] | None = None
    pending_search_classes: list[str] | None = None
    switch_to_auto: bool = False

    # One-shot actions
    take_snapshot: bool = False
    save_screenshot: bool = False
    export_3d: bool = False
    tsdf_capture: bool = False
    tsdf_finish: bool = False

    @property
    def draw_mode(self) -> str:
        return DRAW_MODES[self.draw_mode_idx]


def _handle_typing_key(key: int, state: AppState) -> None:
    if key in (13, 10):
        classes = [c.strip() for c in state.search_buffer.split(",") if c.strip()]
        state.typing_search = False
        if classes:
            state.pending_search_classes = classes
        else:
            state.switch_to_auto = True
        state.search_buffer = ""
    elif key == 27:
        state.typing_search = False
        state.search_buffer = ""
    elif key in (8, 127):
        state.search_buffer = state.search_buffer[:-1]
    elif 32 <= key <= 126:
        state.search_buffer += chr(key)


def handle_key(key: int, state: AppState, cfg: BaseConfig) -> None:
    if key == -1:
        return
    key &= 0xFF

    if state.typing_search:
        _handle_typing_key(key, state)
        return

    if key in (ord("q"), ord("Q")):
        state.running = False
    elif key in (ord("m"), ord("M")):
        state.draw_mode_idx = (state.draw_mode_idx + 1) % len(DRAW_MODES)
    elif key in (ord("p"), ord("P")):
        state.show_profiler = not state.show_profiler
    elif key in (ord("h"), ord("H")):
        state.hires = not state.hires
    elif key == ord(" "):
        if state.snapshot_active:
            state.snapshot_active = False
            state.snapshot_frame = None
            state.snapshot_detections = []
            state.snapshot_depth = None
            state.view_3d = False
        else:
            state.take_snapshot = True
    elif key == ord("3") and state.snapshot_active:
        state.view_3d = not state.view_3d
    elif key in (ord("r"), ord("R")) and state.snapshot_active and state.view_3d:
        state.yaw = 0.35
        state.pitch = -0.15
        state.zoom = 1.0
    elif key in (ord("t"), ord("T")):
        state.typing_search = True
        state.search_buffer = ""
    elif key in (ord("a"), ord("A")):
        state.switch_to_auto = True
    elif key in (ord("+"), ord("=")):
        state.conf = min(0.95, round(state.conf + cfg.conf_step, 2))
    elif key in (ord("-"), ord("_")):
        state.conf = max(0.05, round(state.conf - cfg.conf_step, 2))
    elif key in (ord("s"), ord("S")):
        state.save_screenshot = True
    elif key in (ord("f"), ord("F")):
        state.face_mesh = not state.face_mesh
    elif key in (ord("e"), ord("E")):
        state.export_3d = True
    elif key in (ord("v"), ord("V")):
        state.tsdf_capture = True
    elif key in (ord("g"), ord("G")):
        state.tsdf_finish = True
    elif key == ord("["):
        state.scan_spacing = max(6, state.scan_spacing - 2)
        state.mesh_spacing = max(12, state.mesh_spacing - 4)
    elif key == ord("]"):
        state.scan_spacing = min(48, state.scan_spacing + 2)
        state.mesh_spacing = min(80, state.mesh_spacing + 4)
