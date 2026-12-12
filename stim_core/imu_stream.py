"""Smartphone IMU fusion: real-time gravity lock and gyro-assisted homography pre-warping."""

from collections import deque
from dataclasses import dataclass
import json
import math
import socket
import threading
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class IMUSample:
    """Single 6-DoF inertial measurement in camera/phone coordinates."""

    timestamp_s: float
    accel: np.ndarray  # (3,) m/s^2
    gyro: np.ndarray   # (3,) rad/s


class IMURingBuffer:
    """Thread-safe ring buffer with latency-compensated gyro integration and wiggle sync."""

    def __init__(self, max_seconds: float = 2.0, nominal_hz: int = 200) -> None:
        self._buf: deque[IMUSample] = deque(maxlen=int(max_seconds * nominal_hz))
        self._lock = threading.Lock()
        self.latency_offset_s: float = 0.090  # Default 90 ms DroidCam transport lag
        # Extrinsic rotation: Phone IMU frame -> OpenCV Camera frame (X right, Y down, Z forward)
        self.R_cam_imu: np.ndarray = np.array(
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )

    def push(self, t: float, accel: np.ndarray, gyro: np.ndarray) -> None:
        """Append a timestamped IMU sample."""
        with self._lock:
            self._buf.append(
                IMUSample(
                    timestamp_s=float(t),
                    accel=np.asarray(accel, dtype=np.float64),
                    gyro=np.asarray(gyro, dtype=np.float64),
                )
            )

    def integrate_rotation(self, t_prev_frame: float, t_curr_frame: float) -> np.ndarray:
        """Integrate gyro between camera timestamps compensating for transport latency."""
        t0 = float(t_prev_frame) - self.latency_offset_s
        t1 = float(t_curr_frame) - self.latency_offset_s
        with self._lock:
            if t1 <= t0 or len(self._buf) < 2:
                return np.eye(3, dtype=np.float64)
            samples = [s for s in self._buf if t0 <= s.timestamp_s <= t1]

        if len(samples) < 2:
            return np.eye(3, dtype=np.float64)

        R_total = np.eye(3, dtype=np.float64)
        for i in range(1, len(samples)):
            dt = samples[i].timestamp_s - samples[i - 1].timestamp_s
            if dt <= 0.0 or dt > 0.1:
                continue
            omega_mid = 0.5 * (samples[i - 1].gyro + samples[i].gyro)
            omega_cam = self.R_cam_imu @ omega_mid
            dR = Rotation.from_rotvec(omega_cam * dt).as_matrix()
            R_total = dR @ R_total
        return R_total

    def estimate_latency_offset(
        self,
        cam_times: np.ndarray,
        cam_ang_speed: np.ndarray,
        max_lag_s: float = 0.25,
    ) -> float:
        """Cross-correlate optical-flow angular speed against gyro magnitude to solve lag."""
        with self._lock:
            buf_snap = list(self._buf)
        if len(buf_snap) < 50 or len(cam_times) < 20:
            return self.latency_offset_s

        imu_t = np.array([s.timestamp_s for s in buf_snap], dtype=np.float64)
        imu_w = np.array([np.linalg.norm(s.gyro) for s in buf_snap], dtype=np.float64)

        t_start = max(float(cam_times[0]), float(imu_t[0]))
        t_end = min(float(cam_times[-1]), float(imu_t[-1]))
        if t_end - t_start < 1.0:
            return self.latency_offset_s

        grid = np.arange(t_start, t_end, 0.01)
        sig_cam = np.interp(grid, cam_times, cam_ang_speed)
        sig_imu = np.interp(grid, imu_t, imu_w)
        sig_cam = sig_cam - sig_cam.mean()
        sig_imu = sig_imu - sig_imu.mean()

        corr = np.correlate(sig_cam, sig_imu, mode="full")
        lags = np.arange(-len(grid) + 1, len(grid)) * 0.01
        valid = (lags >= 0.0) & (lags <= max_lag_s)
        if not np.any(valid):
            return self.latency_offset_s
        best_lag = float(lags[valid][np.argmax(corr[valid])])
        self.latency_offset_s = best_lag
        return best_lag


def rotation_from_gyro(gyro_rad_s: np.ndarray, dt: float) -> np.ndarray:
    """Integrate angular velocity omega * dt into a 3x3 SO(3) rotation matrix."""
    dtheta = np.asarray(gyro_rad_s, dtype=np.float64) * float(dt)
    angle = float(np.linalg.norm(dtheta))
    if angle < 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = dtheta / angle
    kx, ky, kz = axis
    K = np.array(
        [
            [0.0, -kz, ky],
            [kz, 0.0, -kx],
            [-ky, kx, 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def gyro_homography(K: np.ndarray, gyro_rad_s: np.ndarray, dt: float) -> np.ndarray:
    """Compute pure-rotation homography H = K R(omega * dt) K^-1."""
    K_f = np.asarray(K, dtype=np.float64)
    R = rotation_from_gyro(gyro_rad_s, dt)
    return K_f @ R @ np.linalg.inv(K_f)


def prewarp_mask(mask: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Warp a 2D binary/uint8 mask using pure-rotation homography H."""
    h, w = mask.shape[:2]
    return cv2.warpPerspective(mask, H.astype(np.float64), (w, h), flags=cv2.INTER_NEAREST)


def prewarp_box(
    xyxy: tuple[float, float, float, float],
    H: np.ndarray,
) -> tuple[float, float, float, float]:
    """Warp an axis-aligned 2D bounding box (x1, y1, x2, y2) via homography H."""
    x1, y1, x2, y2 = xyxy
    corners = np.array(
        [[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]],
        dtype=np.float64,
    )
    warped = (H @ corners.T).T
    w = np.where(np.abs(warped[:, 2:3]) > 1e-6, warped[:, 2:3], 1e-6)
    pts = warped[:, :2] / w
    return (
        float(pts[:, 0].min()),
        float(pts[:, 1].min()),
        float(pts[:, 0].max()),
        float(pts[:, 1].max()),
    )


def gravity_alignment_rotation(
    gravity_vec: np.ndarray,
    target_up: np.ndarray = np.array([0.0, -1.0, 0.0]),
) -> np.ndarray:
    """Return 3x3 rotation R aligning -gravity_vec (world up in camera coords) to target_up."""
    g = np.asarray(gravity_vec, dtype=np.float64)
    g_norm = float(np.linalg.norm(g))
    if g_norm < 1e-9:
        return np.eye(3, dtype=np.float64)
    up_src = -g / g_norm
    up_dst = np.asarray(target_up, dtype=np.float64)
    up_dst /= max(float(np.linalg.norm(up_dst)), 1e-9)

    dot = float(np.clip(np.dot(up_src, up_dst), -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-8:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(up_src[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        axis = np.cross(up_src, ortho)
        axis /= np.linalg.norm(axis)
        return rotation_from_gyro(axis, math.pi)

    v = np.cross(up_src, up_dst)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) / (1.0 + dot)


class ComplementaryGravityFilter:
    """Complementary filter fusing accelerometer and gyroscope into unit gravity vector g."""

    def __init__(self, alpha: float = 0.98) -> None:
        self.alpha = float(alpha)
        self._g = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        self._last_ts: float | None = None

    def update(self, accel: np.ndarray, gyro: np.ndarray, timestamp_s: float) -> np.ndarray:
        """Update gravity estimate with new accel (m/s^2) and gyro (rad/s)."""
        a = np.asarray(accel, dtype=np.float64)
        w = np.asarray(gyro, dtype=np.float64)

        if self._last_ts is not None:
            dt = max(0.0, min(0.2, float(timestamp_s) - self._last_ts))
            if dt > 0.0:
                R = rotation_from_gyro(-w, dt)
                self._g = R @ self._g

        self._last_ts = float(timestamp_s)

        a_norm = float(np.linalg.norm(a))
        if 5.5 <= a_norm <= 14.5:
            a_unit = a / a_norm
            self._g = self.alpha * self._g + (1.0 - self.alpha) * a_unit

        g_norm = float(np.linalg.norm(self._g))
        if g_norm > 1e-9:
            self._g /= g_norm
        return self._g.copy()

    @property
    def gravity(self) -> np.ndarray:
        return self._g.copy()


def parse_imu_packet(raw: str | bytes, now_s: float | None = None) -> IMUSample | None:
    """Parse SensorServer JSON or HyperIMU CSV/JSON IMU packet."""
    ts = time.perf_counter() if now_s is None else float(now_s)
    text = raw.decode("utf-8", errors="ignore").strip() if isinstance(raw, bytes) else raw.strip()
    if not text:
        return None

    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return None
        if "accel" in data and "gyro" in data:
            return IMUSample(
                timestamp_s=float(data.get("timestamp", ts)),
                accel=np.asarray(data["accel"][:3], dtype=np.float64),
                gyro=np.asarray(data["gyro"][:3], dtype=np.float64),
            )
        vals = data.get("values")
        if isinstance(vals, list) and len(vals) >= 3:
            sensor_type = str(data.get("type", "")).lower()
            arr = np.asarray(vals[:3], dtype=np.float64)
            if "gyro" in sensor_type:
                return IMUSample(timestamp_s=ts, accel=np.zeros(3), gyro=arr)
            return IMUSample(timestamp_s=ts, accel=arr, gyro=np.zeros(3))
        return None

    parts = [p.strip() for p in text.split(",") if p.strip()]
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 6:
        return IMUSample(timestamp_s=ts, accel=np.array(nums[:3]), gyro=np.array(nums[3:6]))
    if len(nums) >= 7:
        return IMUSample(timestamp_s=nums[0], accel=np.array(nums[1:4]), gyro=np.array(nums[4:7]))
    return None


class IMUStream:
    """Background IMU receiver (UDP for HyperIMU or WebSocket for SensorServer)."""

    def __init__(self, endpoint: str | None = None, alpha: float = 0.98) -> None:
        self.endpoint = endpoint
        self._filter = ComplementaryGravityFilter(alpha=alpha)
        self.ring_buffer = IMURingBuffer()
        self._lock = threading.Lock()
        self._history: deque[IMUSample] = deque(maxlen=256)
        self._last_consumed_ts: float | None = None
        self._running = False
        self._thread: threading.Thread | None = None

        if endpoint:
            self.start(endpoint)

    def start(self, endpoint: str) -> None:
        """Start background listener on udp://host:port or ws://host:port."""
        if self._running:
            return
        self.endpoint = endpoint
        self._running = True
        target = self._run_ws if endpoint.startswith("ws://") else self._run_udp
        self._thread = threading.Thread(target=target, args=(endpoint,), daemon=True)
        self._thread.start()

    def push_sample(self, sample: IMUSample) -> None:
        """Ingest a parsed IMUSample (used by listeners and offline replay/tests)."""
        self.ring_buffer.push(sample.timestamp_s, sample.accel, sample.gyro)
        with self._lock:
            self._filter.update(sample.accel, sample.gyro, sample.timestamp_s)
            self._history.append(sample)

    def integrate_rotation(self, t_prev_frame: float, t_curr_frame: float) -> np.ndarray:
        """Latency-compensated gyro rotation between two camera frame timestamps."""
        return self.ring_buffer.integrate_rotation(t_prev_frame, t_curr_frame)

    def latest_gravity(self) -> np.ndarray:
        """Return the latest unit gravity vector in camera coordinates."""
        with self._lock:
            return self._filter.gravity

    def gravity_alignment(self, target_up: np.ndarray = np.array([0.0, -1.0, 0.0])) -> np.ndarray:
        """Return 3x3 rotation aligning -gravity to target_up."""
        return gravity_alignment_rotation(self.latest_gravity(), target_up=target_up)

    def consume_delta_rotation(self, up_to_ts: float | None = None) -> np.ndarray:
        """Integrate queued gyro samples since last call into a 3x3 rotation matrix."""
        with self._lock:
            if not self._history:
                return np.eye(3, dtype=np.float64)
            R_total = np.eye(3, dtype=np.float64)
            prev_ts = self._last_consumed_ts
            for sample in self._history:
                if up_to_ts is not None and sample.timestamp_s > up_to_ts:
                    continue
                if prev_ts is not None and sample.timestamp_s > prev_ts:
                    dt = min(0.1, sample.timestamp_s - prev_ts)
                    R_total = rotation_from_gyro(sample.gyro, dt) @ R_total
                prev_ts = sample.timestamp_s
            if prev_ts is not None:
                self._last_consumed_ts = prev_ts
            return R_total

    def _run_udp(self, endpoint: str) -> None:
        addr = endpoint.replace("udp://", "")
        host, _, port_s = addr.partition(":")
        host = host or "0.0.0.0"
        port = int(port_s or 5555)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(0.2)
        try:
            sock.bind((host, port))
            while self._running:
                try:
                    data, _ = sock.recvfrom(4096)
                except socket.timeout:
                    continue
                sample = parse_imu_packet(data)
                if sample is not None:
                    self.push_sample(sample)
        finally:
            sock.close()

    def _run_ws(self, endpoint: str) -> None:
        try:
            import asyncio
            import websockets
        except ImportError:
            return

        async def _listen() -> None:
            while self._running:
                try:
                    async with websockets.connect(endpoint, open_timeout=2.0) as ws:
                        while self._running:
                            msg = await asyncio.wait_for(ws.recv(), timeout=0.5)
                            sample = parse_imu_packet(msg)
                            if sample is not None:
                                self.push_sample(sample)
                except Exception:
                    await asyncio.sleep(0.5)

        asyncio.run(_listen())

    def close(self) -> None:
        """Stop background IMU listener."""
        self._running = False
