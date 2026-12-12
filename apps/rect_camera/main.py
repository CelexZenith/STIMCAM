"""Project B: Precision Rectangle & 3D OBB Camera main loop."""

import argparse
import os
import time
import cv2
import numpy as np
import torch
from apps.rect_camera.controls import AppState, handle_key
from apps.rect_camera.obb3d import fit_manhattan_frame, fit_object_obb
from apps.rect_camera.renderer import draw, draw_hud
from stim_core.auto_scale import AutoScaleCalibrator
from stim_core.cad_bridge import CADBridgeServer
from stim_core.calibration import backproject_pixel, load_intrinsics
from stim_core.config import load_config
from stim_core.depth import AsyncDepth, estimate_distance_m
from stim_core.depth_repair import repair_mirror_glass_depth
from stim_core.detector import AsyncDetector
from stim_core.filters import TrackFilter
from stim_core.hand_measure import HandMeasureOverlay
from stim_core.imu_stream import IMUStream
from stim_core.orient3d import OrientAnythingWorker
from stim_core.profiler import StageProfiler
from stim_core.rerun_logger import RerunLogger
from stim_core.scene_graph import SceneGraph, semantic_sanity_check, snap_contact_obbs
from stim_core.snapshot import SnapshotRefiner
from stim_core.sources import FrameRecorder, WebcamSource, open_source
from stim_core.track_memory import TrackMemory


def _apply_thread_budgets(cfg) -> None:
    cv2.setNumThreads(cfg.opencv_threads)
    torch.set_num_threads(cfg.detector_threads)
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass


def _save_capture(image, captures_dir: str) -> str:
    os.makedirs(captures_dir, exist_ok=True)
    filename = time.strftime("rect_%Y%m%d_%H%M%S.png")
    path = os.path.join(captures_dir, filename)
    cv2.imwrite(path, image)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="STIM Precision Rectangle & 3D OBB Camera")
    parser.add_argument("--source", default=None, help="Webcam index, video file, or image folder")
    parser.add_argument("--record", default=None, help="Optional MP4 path to record raw frames")
    parser.add_argument("--profile", default="profiles/fast_cpu.toml", help="TOML config profile")
    parser.add_argument("--model", default=None, help="Override detection model (e.g. yolo26n-seg.pt)")
    parser.add_argument("--rerun", action="store_true", help="Stream live 3D telemetry to Rerun viewer")
    parser.add_argument("--rrd", default=None, help="Save Rerun .rrd recording to path")
    parser.add_argument("--loop", action="store_true", help="Loop video/image replay")
    parser.add_argument("--imu", default=None, help="IMU stream endpoint (udp://host:port or ws://host:port)")
    parser.add_argument("--cad-bridge", type=int, default=0, help="TCP port for live Blender/FreeCAD bridge")
    args = parser.parse_args()

    cfg = load_config(args.profile)
    if args.model:
        cfg.model = args.model
    cfg.window_name = "Precision Rectangle & 3D OBB Camera"
    _apply_thread_budgets(cfg)
    intr = load_intrinsics(cfg.intrinsics_path, cfg.width, cfg.height)

    profiler = StageProfiler()
    state = AppState(conf=cfg.conf)
    detector = AsyncDetector(cfg, profiler=profiler)
    snapshot_refiner = SnapshotRefiner(cfg)
    depth_worker = AsyncDepth(cfg, profiler=profiler, alpha=intr.affine_alpha, beta=intr.affine_beta)
    track_memory = TrackMemory(confirm_thresh=min(0.35, cfg.conf))
    track_filters: dict[int, TrackFilter] = {}
    scene_graph = SceneGraph()
    hand_measure = HandMeasureOverlay()
    rr_logger = RerunLogger(save_path=args.rrd) if (args.rerun or args.rrd) else None
    imu_ep = args.imu if args.imu is not None else cfg.imu_endpoint
    imu_stream = IMUStream(imu_ep or None)
    auto_scale = AutoScaleCalibrator() if cfg.auto_scale_enabled else None
    orient_worker = OrientAnythingWorker(use_neural=cfg.orient_neural)
    bridge_port = args.cad_bridge if args.cad_bridge > 0 else cfg.cad_bridge_port
    cad_bridge = CADBridgeServer(port=bridge_port) if bridge_port > 0 else None
    if cad_bridge is not None:
        cad_bridge.start()
    K_mat = np.array([[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.linalg.inv(K_mat)

    source_arg = args.source if args.source is not None else cfg.camera_index
    source = open_source(source_arg, cfg.width, cfg.height, loop=args.loop)
    recorder = FrameRecorder(args.record) if args.record else None

    status_msg = ""
    status_until = 0.0
    last_dets_obj = None
    plane_normal = None
    frame_counter = 0

    try:
        prev_time = time.perf_counter()
        fps = 0.0

        while state.running:
            if state.pending_search_classes is not None:
                classes = state.pending_search_classes
                state.pending_search_classes = None
                detector.set_search_classes(classes)
                state.search_classes = classes
                status_msg = f"Searching for: {', '.join(classes)}"
                status_until = time.perf_counter() + 3.0

            if state.switch_to_auto:
                state.switch_to_auto = False
                detector.set_auto_mode()
                state.search_classes = None
                status_msg = "Switched to automatic mode"
                status_until = time.perf_counter() + 3.0

            if state.snapshot_active and state.snapshot_frame is not None:
                base_frame = state.snapshot_frame
                detections = state.snapshot_detections
                depth_m = state.snapshot_depth if state.show_distance else None
            else:
                with profiler.track("capture"):
                    pkt = source.read()
                if pkt is None:
                    if not isinstance(source, WebcamSource) and not args.loop:
                        break
                    handle_key(cv2.waitKey(10), state, cfg)
                    continue
                frame = pkt.frame
                if recorder is not None:
                    recorder.write(frame)

                if state.take_snapshot:
                    state.take_snapshot = False
                    state.snapshot_frame = frame.copy()
                    state.snapshot_detections = snapshot_refiner.run(
                        state.snapshot_frame, conf=state.conf, search_classes=state.search_classes
                    )
                    state.snapshot_depth = (
                        depth_worker.estimate_sync(state.snapshot_frame)
                        if (state.show_distance or state.draw_mode == "3d_obb")
                        else None
                    )
                    state.snapshot_active = True
                    base_frame = state.snapshot_frame
                    detections = state.snapshot_detections
                    depth_m = state.snapshot_depth
                else:
                    imgsz = cfg.hires_imgsz if state.hires else cfg.imgsz
                    detector.submit(frame, imgsz=imgsz, conf=state.conf)
                    if state.show_distance or state.draw_mode == "3d_obb":
                        depth_worker.submit(frame)
                    raw_dets = detector.latest()
                    if imu_ep:
                        R_delta = imu_stream.consume_delta_rotation()
                        if not np.allclose(R_delta, np.eye(3)):
                            track_memory.prewarp_gyro(K_mat @ R_delta @ K_inv)
                    track_memory.confirm_thresh = min(0.35, state.conf)
                    if raw_dets is not last_dets_obj:
                        last_dets_obj = raw_dets
                        detections = track_memory.update(frame, raw_dets)
                    else:
                        detections = track_memory.step_between(frame)
                    depth_m = depth_worker.latest() if (state.show_distance or state.draw_mode == "3d_obb") else None
                    base_frame = frame

            if depth_m is not None and detections and cfg.repair_mirror_depth:
                depth_m, _ = repair_mirror_glass_depth(depth_m, detections, intr)

            if depth_m is not None and detections and auto_scale is not None:
                scale_alpha = auto_scale.update_from_detections(detections, depth_m, intr)
                if scale_alpha is not None:
                    depth_worker.set_affine(intr.affine_alpha * scale_alpha, intr.affine_beta)

            frame_counter += 1
            if (state.draw_mode == "3d_obb" or state.watchdog_active) and depth_m is not None and frame_counter % 30 == 1:
                room_frame = fit_manhattan_frame(depth_m, intr)
                plane_normal = room_frame.ny if room_frame is not None else None

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt

            orientations = {}
            obbs_by_id = {}
            bridge_obbs = []
            g_cam = imu_stream.latest_gravity() if imu_ep else None
            # Update persistent 3D scene graph & semantic sanity filter
            if depth_m is not None and detections:
                sane_dets = []
                for d in detections:
                    ys, xs = np.nonzero(d.mask)
                    if len(xs) == 0:
                        continue
                    z_obj = estimate_distance_m(d.mask, depth_m)
                    if z_obj is not None and d.track_id is not None:
                        p3d = backproject_pixel(float(xs.mean()), float(ys.mean()), z_obj, intr)
                        height_m = float(np.dot(plane_normal, p3d)) if plane_normal is not None else None
                        if not semantic_sanity_check(d.label, height_m):
                            continue
                        x0_b, x1_b = int(xs.min()), int(xs.max()) + 1
                        y0_b, y1_b = int(ys.min()), int(ys.max()) + 1
                        orient_worker.submit_if_new(d.track_id, base_frame[y0_b:y1_b, x0_b:x1_b], d.label)
                        ori = orient_worker.get(d.track_id)
                        if ori is not None:
                            orientations[d.track_id] = ori
                        obb = fit_object_obb(
                            d.mask, depth_m, intr, plane_normal=plane_normal, g_cam=g_cam
                        )
                        ext = obb.extents_cm if obb is not None else (0.0, 0.0, 0.0)
                        if obb is not None:
                            obbs_by_id[d.track_id] = obb
                        scene_graph.upsert(d.track_id, d.label, tuple(p3d), ext, d.confidence, now)
                    sane_dets.append(d)
                detections = sane_dets
                scene_graph.infer_edges()

            if cad_bridge is not None and obbs_by_id:
                snap_contact_obbs(scene_graph.edges, obbs_by_id)
                for tid, obb in obbs_by_id.items():
                    node = scene_graph.nodes.get(tid)
                    bridge_obbs.append({
                        "track_id": tid,
                        "label": node.label if node is not None else "",
                        "center_m": obb.center_3d.tolist(),
                        "extents_cm": list(obb.extents_cm),
                    })
                cad_bridge.send_scene_update(bridge_obbs, plane_normal=plane_normal)

            if state.capture_watchdog:
                state.capture_watchdog = False
                cnt = scene_graph.capture_baseline()
                state.watchdog_active = True
                status_msg = f"Watchdog baseline locked ({cnt} objects)"
                status_until = now + 3.0

            with profiler.track("geometry"):
                display = draw(
                    base_frame,
                    detections,
                    mode=state.draw_mode,
                    depth_m=depth_m,
                    intr=intr,
                    plane_normal=plane_normal,
                    track_filters=track_filters,
                    timestamp_s=now,
                    min_contour_area=cfg.min_contour_area,
                    orientations=orientations,
                )

            if state.hand_measure:
                display = hand_measure.update_and_draw(display, depth_m, intr)

            if state.watchdog_active:
                diff = scene_graph.diff_baseline()
                wd_msg = f"Watchdog: +{len(diff['added'])} added | -{len(diff['removed'])} removed | ~{len(diff['moved'])} moved"
                cv2.putText(display, wd_msg, (10, display.shape[0] - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 210, 255), 1, cv2.LINE_AA)

            if rr_logger is not None:
                rr_logger.log_frame(base_frame, detections, depth_m=depth_m, profiler=profiler, scene_graph=scene_graph)

            with profiler.track("render"):
                active_status = status_msg if now < status_until else ""
                dropped = detector.dropped_count + depth_worker.dropped_count
                draw_hud(display, fps, state, active_status, profiler=profiler, dropped_frames=dropped)
                if state.save_screenshot:
                    state.save_screenshot = False
                    saved_path = _save_capture(display, cfg.captures_dir)
                    status_msg = f"Saved {saved_path}"
                    status_until = now + 3.0
                cv2.imshow(cfg.window_name, display)
                handle_key(cv2.waitKey(1), state, cfg)
    finally:
        source.close()
        if recorder is not None:
            recorder.close()
        detector.close()
        depth_worker.close()
        hand_measure.close()
        imu_stream.close()
        orient_worker.close()
        if cad_bridge is not None:
            cad_bridge.close()
        scene_graph.save_json()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
