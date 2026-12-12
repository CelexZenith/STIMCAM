"""Project A: 3D Mesh Scanner main loop."""

import argparse
import os
import time
import cv2
import numpy as np
import torch
from apps.mesh_scanner.bake3d import bake_mesh_from_rgbd, export_baked_glb_and_usdz
from apps.mesh_scanner.controls import AppState, handle_key
from apps.mesh_scanner.export3d import TSDFFusionSession, classify_primitive, save_and_view_mesh
from apps.mesh_scanner.face_mesh import FaceMeshOverlay
from apps.mesh_scanner.renderer import draw, draw_3d_scene, draw_hud
from apps.mesh_scanner.scanner import scan_all
from stim_core.auto_scale import AutoScaleCalibrator
from stim_core.cad_export import CADPrimitive, export_primitives_to_step
from stim_core.calibration import backproject_mask, load_intrinsics
from stim_core.config import load_config
from stim_core.depth import AsyncDepth, depth_to_nearness
from stim_core.depth_repair import repair_mirror_glass_depth
from stim_core.detector import AsyncDetector
from stim_core.imu_stream import IMUStream
from stim_core.profiler import StageProfiler
from stim_core.rerun_logger import RerunLogger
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
    filename = time.strftime("capture_%Y%m%d_%H%M%S.png")
    path = os.path.join(captures_dir, filename)
    cv2.imwrite(path, image)
    return path


def _make_mouse_handler(state: AppState):
    drag = {"active": False, "x": 0, "y": 0}

    def on_mouse(event: int, x: int, y: int, flags: int, _param: object) -> None:
        if not (state.snapshot_active and state.view_3d):
            drag["active"] = False
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            drag["active"] = True
            drag["x"], drag["y"] = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            drag["active"] = False
        elif event == cv2.EVENT_MOUSEMOVE and drag["active"]:
            dx = x - drag["x"]
            dy = y - drag["y"]
            drag["x"], drag["y"] = x, y
            state.yaw += dx * 0.008
            state.pitch = max(-1.2, min(1.2, state.pitch - dy * 0.008))
        elif event == cv2.EVENT_MOUSEWHEEL:
            delta = 0.1 if flags > 0 else -0.1
            state.zoom = max(0.4, min(3.0, state.zoom + delta))

    return on_mouse


def main() -> None:
    parser = argparse.ArgumentParser(description="STIM 3D Mesh Scanner")
    parser.add_argument("--source", default=None, help="Webcam index, video file, or image folder")
    parser.add_argument("--record", default=None, help="Optional MP4 path to record raw frames")
    parser.add_argument("--profile", default="profiles/fast_cpu.toml", help="TOML config profile")
    parser.add_argument("--model", default=None, help="Override detection model (e.g. yolo26n-seg.pt)")
    parser.add_argument("--rerun", action="store_true", help="Stream live 3D telemetry to Rerun viewer")
    parser.add_argument("--rrd", default=None, help="Save Rerun .rrd recording to path")
    parser.add_argument("--loop", action="store_true", help="Loop video/image replay")
    parser.add_argument("--imu", default=None, help="IMU stream endpoint (udp://host:port or ws://host:port)")
    args = parser.parse_args()

    cfg = load_config(args.profile)
    if args.model:
        cfg.model = args.model
    _apply_thread_budgets(cfg)
    intr = load_intrinsics(cfg.intrinsics_path, cfg.width, cfg.height)

    profiler = StageProfiler()
    state = AppState(conf=cfg.conf, scan_spacing=cfg.scan_spacing, mesh_spacing=cfg.mesh_spacing)
    detector = AsyncDetector(cfg, profiler=profiler)
    snapshot_refiner = SnapshotRefiner(cfg)
    depth_worker = AsyncDepth(cfg, profiler=profiler, alpha=intr.affine_alpha, beta=intr.affine_beta)
    face_overlay = FaceMeshOverlay(cfg.face_landmarker_model)
    track_memory = TrackMemory(confirm_thresh=min(0.35, cfg.conf))
    rr_logger = RerunLogger(save_path=args.rrd) if (args.rerun or args.rrd) else None
    tsdf_session = None
    tsdf_prev_ts: float | None = None
    auto_scale = AutoScaleCalibrator() if cfg.auto_scale_enabled else None
    imu_ep = args.imu if args.imu is not None else cfg.imu_endpoint
    imu_stream = IMUStream(imu_ep or None)
    K_mat = np.array([[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.linalg.inv(K_mat)

    source_arg = args.source if args.source is not None else cfg.camera_index
    source = open_source(source_arg, cfg.width, cfg.height, loop=args.loop)
    recorder = FrameRecorder(args.record) if args.record else None

    status_msg = ""
    status_until = 0.0
    last_dets_obj = None

    cv2.namedWindow(cfg.window_name)
    cv2.setMouseCallback(cfg.window_name, _make_mouse_handler(state))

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
                    state.snapshot_depth = depth_worker.estimate_sync(state.snapshot_frame)
                    state.snapshot_active = True
                    state.view_3d = True
                    state.yaw, state.pitch, state.zoom = 0.35, -0.15, 1.0
                    base_frame = state.snapshot_frame
                    detections = state.snapshot_detections
                else:
                    imgsz = cfg.hires_imgsz if state.hires else cfg.imgsz
                    detector.submit(frame, imgsz=imgsz, conf=state.conf)
                    if state.draw_mode == "scan" or state.tsdf_capture:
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
                    base_frame = frame

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt

            with profiler.track("geometry"):
                if state.snapshot_active and state.view_3d and state.snapshot_depth is not None:
                    display = draw_3d_scene(
                        base_frame,
                        detections,
                        state.snapshot_depth,
                        yaw=state.yaw,
                        pitch=state.pitch,
                        zoom=state.zoom,
                        spacing=state.mesh_spacing,
                        min_contour_area=cfg.min_contour_area,
                    )
                elif state.draw_mode == "scan":
                    live_d = state.snapshot_depth if state.snapshot_active else depth_worker.latest()
                    nearness = depth_to_nearness(live_d) if live_d is not None else None
                    display = scan_all(
                        base_frame,
                        [d.mask for d in detections],
                        nearness,
                        spacing=state.scan_spacing,
                        bend=cfg.scan_bend,
                        now=now,
                    )
                else:
                    display = draw(
                        base_frame,
                        detections,
                        mode=state.draw_mode,
                        spacing=state.mesh_spacing,
                        min_contour_area=cfg.min_contour_area,
                    )

            if state.face_mesh and not (state.snapshot_active and state.view_3d):
                display = face_overlay.draw(display)
                if auto_scale is not None and face_overlay.last_iris_and_yaw is not None:
                    live_d_face = state.snapshot_depth if state.snapshot_active else depth_worker.latest()
                    if live_d_face is not None:
                        l_ir, r_ir, yaw_deg = face_overlay.last_iris_and_yaw
                        mx = int(np.clip(0.5 * (l_ir[0] + r_ir[0]), 0, live_d_face.shape[1] - 1))
                        my = int(np.clip(0.5 * (l_ir[1] + r_ir[1]), 0, live_d_face.shape[0] - 1))
                        z_face = float(live_d_face[my, mx])
                        new_a, _locked = auto_scale.update_from_face_iris_guarded(
                            l_ir, r_ir, z_face, intr.fx, face_yaw_deg=yaw_deg
                        )
                        depth_worker.set_affine(intr.affine_alpha * new_a, intr.affine_beta)

            if state.export_3d:
                state.export_3d = False
                if not detections:
                    status_msg = "No object detected to export"
                else:
                    largest = max(detections, key=lambda d: int(d.mask.sum()))
                    export_depth = (
                        state.snapshot_depth
                        if state.snapshot_active and state.snapshot_depth is not None
                        else depth_worker.estimate_sync(base_frame)
                    )
                    if cfg.repair_mirror_depth:
                        export_depth, _ = repair_mirror_glass_depth(export_depth, detections, intr)
                    out_path = os.path.join(cfg.scans_dir, "scan.obj")
                    ok = save_and_view_mesh(
                        largest.mask, export_depth, path=out_path, intr=intr, step=cfg.export_step
                    )
                    if ok and cfg.bake_uv_export:
                        baked = bake_mesh_from_rgbd(
                            largest.mask, export_depth, base_frame, intr=intr, step=cfg.export_step
                        )
                        if baked is not None:
                            export_baked_glb_and_usdz(baked, os.path.join(cfg.scans_dir, "scan_baked"))
                        pts3 = backproject_mask(largest.mask, export_depth, intr, step=cfg.export_step)
                        if len(pts3) >= 20:
                            kind = classify_primitive(pts3)
                            center = tuple(float(v) for v in pts3.mean(axis=0))
                            ext = tuple(float(max(v, 0.01)) for v in (pts3.max(axis=0) - pts3.min(axis=0)))
                            export_primitives_to_step(
                                [CADPrimitive(name=largest.label, kind=kind, center_m=center, extents_m=ext)],
                                os.path.join(cfg.scans_dir, "scan.step"),
                            )
                    status_msg = f"Exported {largest.label} -> {out_path}" if ok else "Object too small"
                status_until = now + 3.5

            if state.tsdf_capture:
                state.tsdf_capture = False
                if tsdf_session is None:
                    tsdf_session = TSDFFusionSession(intr)
                d_tsdf = depth_worker.estimate_sync(base_frame)
                r_gyro = (
                    imu_stream.integrate_rotation(tsdf_prev_ts, now)
                    if (imu_ep and tsdf_prev_ts is not None)
                    else None
                )
                tsdf_prev_ts = now
                cnt = tsdf_session.integrate(base_frame, d_tsdf, R_curr_prev_gyro=r_gyro)
                status_msg = f"TSDF integrated frame #{cnt} (G to export)"
                status_until = now + 3.0

            if state.tsdf_finish:
                state.tsdf_finish = False
                if tsdf_session is not None:
                    out_tsdf = os.path.join(cfg.scans_dir, "tsdf_scan.obj")
                    ok = tsdf_session.export_and_view(out_tsdf)
                    status_msg = f"TSDF exported -> {out_tsdf}" if ok else "TSDF empty"
                    tsdf_session = None
                else:
                    status_msg = "Press V first to capture TSDF frames"
                status_until = now + 3.5

            with profiler.track("render"):
                if rr_logger is not None:
                    live_d_rr = state.snapshot_depth if state.snapshot_active else depth_worker.latest()
                    rr_logger.log_frame(base_frame, detections, depth_m=live_d_rr, profiler=profiler)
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
        face_overlay.close()
        imu_stream.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
