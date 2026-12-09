"""Keyboard controls and application state for Precision Rectangle & 3D OBB Camera."""

from dataclasses import dataclass, field
from stim_core.config import BaseConfig

DRAW_MODES = ("both", "oriented", "axis", "3d_obb")


@dataclass
class AppState:
    """Mutable runtime state controlled by keyboard shortcuts."""

    running: bool = True
    draw_mode_idx: int = 0
    hires: bool = False
    show_distance: bool = True
    show_profiler: bool = False
    hand_measure: bool = False
    watchdog_active: bool = False
    snapshot_active: bool = False
    snapshot_frame: object = None
    snapshot_detections: list = field(default_factory=list)
    snapshot_depth: object = None
    conf: float = 0.25

    typing_search: bool = False
    search_buffer: str = ""
    search_classes: list[str] | None = None
    pending_search_classes: list[str] | None = None
    switch_to_auto: bool = False

    take_snapshot: bool = False
    save_screenshot: bool = False
    capture_watchdog: bool = False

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
    elif key in (ord("d"), ord("D")):
        state.show_distance = not state.show_distance
    elif key in (ord("p"), ord("P")):
        state.show_profiler = not state.show_profiler
    elif key in (ord("k"), ord("K")):
        state.hand_measure = not state.hand_measure
    elif key in (ord("w"), ord("W")):
        if state.watchdog_active:
            state.watchdog_active = False
        else:
            state.capture_watchdog = True
    elif key in (ord("h"), ord("H")):
        state.hires = not state.hires
    elif key == ord(" "):
        if state.snapshot_active:
            state.snapshot_active = False
            state.snapshot_frame = None
            state.snapshot_detections = []
            state.snapshot_depth = None
        else:
            state.take_snapshot = True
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
