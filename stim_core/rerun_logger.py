"""Out-of-process Rerun SDK multimodal logger and .rrd recorder."""

import os
import sys
import numpy as np
from stim_core.profiler import StageProfiler
from stim_core.scene_graph import SceneGraph
from stim_core.types import Detection


class RerunLogger:
    """Streams RGB, metric depth, 2D boxes, scene graph, and profiler metrics to Rerun."""

    def __init__(
        self,
        app_id: str = "stim_spatial",
        spawn: bool = True,
        save_path: str | None = None,
    ) -> None:
        import rerun as rr

        scripts_dir = os.path.dirname(sys.executable)
        if scripts_dir and scripts_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = scripts_dir + os.pathsep + os.environ.get("PATH", "")

        self._rr = rr
        rr.init(app_id, spawn=spawn and save_path is None)
        if save_path:
            rr.save(save_path)
        self._step = 0

    def log_frame(
        self,
        frame_bgr: np.ndarray,
        detections: list[Detection],
        depth_m: np.ndarray | None = None,
        profiler: StageProfiler | None = None,
        scene_graph: SceneGraph | None = None,
    ) -> None:
        """Log one synchronized frame of multimodal data to Rerun."""
        rr = self._rr
        rr.set_time("frame", sequence=self._step)
        self._step += 1

        rr.log("camera/rgb", rr.Image(frame_bgr[:, :, ::-1]))
        if depth_m is not None:
            rr.log("camera/depth", rr.DepthImage(depth_m, meter=1.0))

        if detections:
            mins, sizes, labels = [], [], []
            for d in detections:
                ys, xs = np.nonzero(d.mask)
                if len(xs) == 0:
                    continue
                x0, y0 = int(xs.min()), int(ys.min())
                w, h = int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1
                mins.append([x0, y0])
                sizes.append([w, h])
                labels.append(f"{d.label} {d.confidence:.0%}")
            if mins:
                rr.log("camera/boxes2d", rr.Boxes2D(mins=mins, sizes=sizes, labels=labels))

        if scene_graph is not None and scene_graph.nodes:
            centers = [list(n.centroid_xyz) for n in scene_graph.nodes.values()]
            names = [f"{n.label} #{n.track_id}" for n in scene_graph.nodes.values()]
            rr.log("world/objects", rr.Points3D(centers, labels=names))

        if profiler is not None:
            for stage in ("capture", "detect", "depth", "geometry", "render"):
                p50, p95 = profiler.percentiles_ms(stage)
                if p50 > 0.0:
                    rr.log(f"profiler/{stage}_p50_ms", rr.Scalars(p50))
                    rr.log(f"profiler/{stage}_p95_ms", rr.Scalars(p95))
