"""Deterministic and live FrameSource implementations plus optional MP4 recording."""

import glob
import os
import threading
import time
from typing import Protocol
import cv2
import numpy as np
from stim_core.types import FramePacket


class FrameSource(Protocol):
    """Protocol for webcam, video file, and image sequence sources."""

    def read(self) -> FramePacket | None: ...
    def close(self) -> None: ...


class WebcamSource:
    """Threaded webcam capture implementing FrameSource."""

    def __init__(self, index: int | str = 0, width: int = 640, height: int = 480) -> None:
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera source: {index}")

        # Avoid forcing CAP_PROP_FRAME_WIDTH/HEIGHT on virtual cameras (e.g. DroidCam)
        # because MSMF can corrupt their YUV format into solid green frames.
        if isinstance(index, int) and index == 0:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        self._target_size = (width, height)
        self._lock = threading.Lock()
        self._packet: FramePacket | None = None
        self._index = 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        tw, th = self._target_size
        while self._running:
            ok, frame = self.cap.read()
            if ok:
                if frame.shape[1] != tw or frame.shape[0] != th:
                    frame = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
                pkt = FramePacket(frame=frame, timestamp_ns=time.perf_counter_ns(), index=self._index)
                self._index += 1
                with self._lock:
                    self._packet = pkt
            else:
                time.sleep(0.01)

    def read(self) -> FramePacket | None:
        """Return a copy of the latest captured FramePacket, or None if not ready."""
        with self._lock:
            if self._packet is None:
                return None
            return FramePacket(
                frame=self._packet.frame.copy(),
                timestamp_ns=self._packet.timestamp_ns,
                index=self._packet.index,
            )

    def close(self) -> None:
        """Stop capture thread and release camera."""
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


class VideoFileSource:
    """Deterministic video file reader for replay and benchmarking."""

    def __init__(self, path: str, loop: bool = False) -> None:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Video file not found: {path}")
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video file: {path}")
        self.loop = loop
        self._index = 0

    def read(self) -> FramePacket | None:
        ok, frame = self.cap.read()
        if not ok:
            if self.loop and self._index > 0:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            if not ok:
                return None
        pkt = FramePacket(frame=frame, timestamp_ns=time.perf_counter_ns(), index=self._index)
        self._index += 1
        return pkt

    def close(self) -> None:
        self.cap.release()


class ImageSequenceSource:
    """Deterministic reader over a folder of images or a single image."""

    def __init__(self, path: str, loop: bool = False) -> None:
        if os.path.isfile(path):
            self._files = [path]
        elif os.path.isdir(path):
            exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp")
            files: list[str] = []
            for ext in exts:
                files.extend(glob.glob(os.path.join(path, ext)))
            self._files = sorted(files)
        else:
            raise FileNotFoundError(f"Image source not found: {path}")

        if not self._files:
            raise RuntimeError(f"No images found in: {path}")
        self.loop = loop
        self._index = 0

    def read(self) -> FramePacket | None:
        if self._index >= len(self._files):
            if self.loop:
                self._index = 0
            else:
                return None
        frame = cv2.imread(self._files[self._index])
        if frame is None:
            self._index += 1
            return None
        pkt = FramePacket(frame=frame, timestamp_ns=time.perf_counter_ns(), index=self._index)
        self._index += 1
        return pkt

    def close(self) -> None:
        pass


class FrameRecorder:
    """Records raw BGR frames to an MP4 file (--record)."""

    def __init__(self, path: str, fps: float = 30.0) -> None:
        self.path = path
        self.fps = fps
        self._writer: cv2.VideoWriter | None = None

    def write(self, frame: np.ndarray) -> None:
        if self._writer is None:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(self.path, fourcc, self.fps, (w, h))
        self._writer.write(frame)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None


def open_source(
    source: str | int | None,
    width: int = 640,
    height: int = 480,
    loop: bool = False,
) -> FrameSource:
    """Open a WebcamSource, VideoFileSource, or ImageSequenceSource from CLI/config."""
    if source is None:
        return WebcamSource(0, width, height)
    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        return WebcamSource(int(source), width, height)
    if isinstance(source, str) and (source.startswith("http://") or source.startswith("rtsp://")):
        return WebcamSource(source, width, height)
    if os.path.isdir(source) or source.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
        return ImageSequenceSource(source, loop=loop)
    return VideoFileSource(source, loop=loop)
