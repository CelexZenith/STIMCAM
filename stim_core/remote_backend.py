"""Pluggable LocalOpenVINO and RemoteGRPC frontier backends for normals, 3D completion, and SLAM."""

from dataclasses import dataclass, field
import json
import numpy as np
from stim_core.calibration import CameraIntrinsics
from stim_core.normal_refine import normals_from_depth


class BackendUnavailableError(RuntimeError):
    """Raised when a requested remote GPU worker or model is unreachable."""


@dataclass
class Complete3DAssetResult:
    """Result from SAM 3D Objects or Hunyuan3D 2.1 watertight 3D completion."""

    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray     # (F, 3) int32
    uvs: np.ndarray | None = None
    texture_rgb: np.ndarray | None = None
    model_used: str = "local_fallback"


@dataclass
class SLAMKeyframeResult:
    """Loop-closed global pose and submap update from MASt3R-SLAM / VGGT-SLAM 2.0."""

    pose_4x4: np.ndarray  # (4, 4) float64 camera-to-world
    loop_closed: bool = False
    global_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    backend_name: str = "local_odometry"


class FrontierBackend:
    """Abstract interface for LocalOpenVINO and RemoteGRPC frontier workers."""

    def estimate_normals(
        self,
        frame_bgr: np.ndarray,
        depth_m: np.ndarray | None = None,
        intr: CameraIntrinsics | None = None,
        model: str = "TransNormal-2",
    ) -> np.ndarray:
        """Estimate (H, W, 3) surface normals."""
        raise NotImplementedError

    def reconstruct_complete_3d(
        self,
        frame_bgr: np.ndarray,
        mask: np.ndarray,
        model: str = "SAM-3D-Objects",
    ) -> Complete3DAssetResult:
        """Reconstruct a complete 360-deg watertight mesh from RGB + mask."""
        raise NotImplementedError

    def submit_slam_keyframe(
        self,
        frame_bgr: np.ndarray,
        imu_gravity: np.ndarray | None = None,
        model: str = "VGGT-SLAM-2.0",
    ) -> SLAMKeyframeResult:
        """Submit a keyframe to continuous room-scale SLAM with loop closure."""
        raise NotImplementedError


class LocalOpenVINOBackend(FrontierBackend):
    """Local CPU/OpenVINO backend with fast geometric fallbacks for offline operation."""

    def estimate_normals(
        self,
        frame_bgr: np.ndarray,
        depth_m: np.ndarray | None = None,
        intr: CameraIntrinsics | None = None,
        model: str = "depth_gradient",
    ) -> np.ndarray:
        if depth_m is not None:
            return normals_from_depth(depth_m, intr=intr)
        h, w = frame_bgr.shape[:2]
        out = np.zeros((h, w, 3), dtype=np.float32)
        out[..., 2] = -1.0
        return out

    def reconstruct_complete_3d(
        self,
        frame_bgr: np.ndarray,
        mask: np.ndarray,
        model: str = "local_hull",
    ) -> Complete3DAssetResult:
        ys, xs = np.nonzero(mask)
        if len(xs) < 4:
            return Complete3DAssetResult(
                vertices=np.zeros((0, 3), dtype=np.float32),
                faces=np.zeros((0, 3), dtype=np.int32),
                model_used=model,
            )
        # Lightweight watertight bounding box proxy when GPU backend is offline
        h, w = frame_bgr.shape[:2]
        x0, x1 = float(xs.min()) / w - 0.5, float(xs.max()) / w - 0.5
        y0, y1 = -(float(ys.max()) / h - 0.5), -(float(ys.min()) / h - 0.5)
        z0, z1 = -0.15, 0.15
        verts = np.array(
            [
                [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
            ],
            dtype=np.float32,
        )
        faces = np.array(
            [
                [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
                [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
                [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0],
            ],
            dtype=np.int32,
        )
        return Complete3DAssetResult(vertices=verts, faces=faces, model_used=model)

    def submit_slam_keyframe(
        self,
        frame_bgr: np.ndarray,
        imu_gravity: np.ndarray | None = None,
        model: str = "local_identity",
    ) -> SLAMKeyframeResult:
        return SLAMKeyframeResult(pose_4x4=np.eye(4, dtype=np.float64), backend_name=model)


class RemoteGRPCBackend(FrontierBackend):
    """Remote CUDA GPU worker client over gRPC for TransNormal-2, SAM 3D, Hunyuan3D 2.1, and SLAM."""

    def __init__(self, target: str = "localhost:50051", timeout_s: float = 15.0) -> None:
        self.target = target
        self.timeout_s = timeout_s
        self._channel = None

    def _ensure_channel(self):
        if self._channel is not None:
            return self._channel
        try:
            import grpc
        except ImportError as exc:
            raise BackendUnavailableError("grpcio is not installed") from exc
        self._channel = grpc.insecure_channel(self.target)
        return self._channel

    def _call_json_rpc(self, method: str, payload: dict) -> dict:
        ch = self._ensure_channel()
        try:
            stub = ch.unary_unary(
                f"/stim.FrontierService/{method}",
                request_serializer=lambda d: json.dumps(d).encode("utf-8"),
                response_deserializer=lambda b: json.loads(b.decode("utf-8")),
            )
            return stub(payload, timeout=self.timeout_s)
        except Exception as exc:
            raise BackendUnavailableError(f"RemoteGRPC {method} failed: {exc}") from exc

    def estimate_normals(
        self,
        frame_bgr: np.ndarray,
        depth_m: np.ndarray | None = None,
        intr: CameraIntrinsics | None = None,
        model: str = "TransNormal-2",
    ) -> np.ndarray:
        import cv2
        import base64

        ok, buf = cv2.imencode(".png", frame_bgr)
        if not ok:
            raise BackendUnavailableError("Failed to encode frame")
        resp = self._call_json_rpc(
            "EstimateNormals",
            {"model": model, "image_png_b64": base64.b64encode(buf.tobytes()).decode("ascii")},
        )
        arr = np.asarray(resp["normals"], dtype=np.float32)
        return arr.reshape(frame_bgr.shape[0], frame_bgr.shape[1], 3)

    def reconstruct_complete_3d(
        self,
        frame_bgr: np.ndarray,
        mask: np.ndarray,
        model: str = "SAM-3D-Objects",
    ) -> Complete3DAssetResult:
        import cv2
        import base64

        _, img_buf = cv2.imencode(".png", frame_bgr)
        _, m_buf = cv2.imencode(".png", mask)
        resp = self._call_json_rpc(
            "Reconstruct3D",
            {
                "model": model,
                "image_png_b64": base64.b64encode(img_buf.tobytes()).decode("ascii"),
                "mask_png_b64": base64.b64encode(m_buf.tobytes()).decode("ascii"),
            },
        )
        return Complete3DAssetResult(
            vertices=np.asarray(resp["vertices"], dtype=np.float32),
            faces=np.asarray(resp["faces"], dtype=np.int32),
            model_used=model,
        )

    def submit_slam_keyframe(
        self,
        frame_bgr: np.ndarray,
        imu_gravity: np.ndarray | None = None,
        model: str = "VGGT-SLAM-2.0",
    ) -> SLAMKeyframeResult:
        import cv2
        import base64

        _, img_buf = cv2.imencode(".png", frame_bgr)
        resp = self._call_json_rpc(
            "SubmitSLAMKeyframe",
            {
                "model": model,
                "image_png_b64": base64.b64encode(img_buf.tobytes()).decode("ascii"),
                "imu_gravity": None if imu_gravity is None else imu_gravity.tolist(),
            },
        )
        return SLAMKeyframeResult(
            pose_4x4=np.asarray(resp["pose_4x4"], dtype=np.float64).reshape(4, 4),
            loop_closed=bool(resp.get("loop_closed", False)),
            global_points=np.asarray(resp.get("global_points", []), dtype=np.float32).reshape(-1, 3),
            backend_name=model,
        )


def create_frontier_backend(backend: str = "local", remote_target: str = "localhost:50051") -> FrontierBackend:
    """Factory for LocalOpenVINOBackend or RemoteGRPCBackend."""
    if backend.lower() in ("remote", "remote_grpc", "grpc"):
        return RemoteGRPCBackend(target=remote_target)
    return LocalOpenVINOBackend()
