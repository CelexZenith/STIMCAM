"""Drawing outlines, meshes, 3D scene, and profiler HUD for 3D Mesh Scanner."""

import cv2
import numpy as np
from apps.mesh_scanner.controls import AppState
from apps.mesh_scanner.geometry import contours_of, mesh_triangles
from stim_core.depth import lift_mesh_to_3d, project_3d_to_2d
from stim_core.profiler import StageProfiler
from stim_core.types import Detection


def colour_for(key: int) -> tuple[int, int, int]:
    """Return a deterministic bright BGR colour for a track ID or label key."""
    rng = np.random.default_rng(abs(key))
    return tuple(int(v) for v in rng.integers(80, 256, 3))


def draw(
    frame: np.ndarray,
    detections: list[Detection],
    mode: str = "both",
    spacing: int = 28,
    min_contour_area: int = 40,
) -> np.ndarray:
    """Render tinted masks, contours, 2D meshes, and labels onto a copy of frame."""
    out = frame.copy()
    max_area = int(0.85 * frame.shape[0] * frame.shape[1])
    for d in detections:
        if int(np.count_nonzero(d.mask)) > max_area:
            continue
        key = d.track_id if d.track_id is not None else sum(map(ord, d.label))
        fade = max(0.2, min(1.0, float(d.alpha)))
        colour = tuple(int(c * fade) for c in colour_for(key))
        contours = contours_of(d.mask, min_area=min_contour_area)
        if not contours:
            continue

        x, y, w, h = cv2.boundingRect(np.vstack(contours))
        roi_out = out[y : y + h, x : x + w]
        roi_mask = d.mask[y : y + h, x : x + w].astype(bool)
        if np.any(roi_mask):
            tinted = (
                roi_out[roi_mask].astype(np.uint16) * 4 + np.array(colour, dtype=np.uint16)
            ) // 5
            roi_out[roi_mask] = tinted.astype(np.uint8)

        if mode in ("mesh", "both"):
            tris = mesh_triangles(d.mask, contours, spacing)
            if tris:
                cv2.polylines(out, tris, True, colour, 1, cv2.LINE_AA)
        if mode in ("outline", "both"):
            cv2.drawContours(out, contours, -1, colour, 2, cv2.LINE_AA)

        lx, ly, _, _ = cv2.boundingRect(max(contours, key=cv2.contourArea))
        text = f"{d.label} {d.confidence:.0%}"
        cv2.putText(
            out,
            text,
            (lx, max(ly - 6, 50)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            colour,
            1,
            cv2.LINE_AA,
        )
    return out


def draw_hud(
    frame: np.ndarray,
    fps: float,
    state: AppState,
    status_msg: str = "",
    profiler: StageProfiler | None = None,
    dropped_frames: int = 0,
) -> np.ndarray:
    """Draw FPS, mode badges, profiler overlay (P), and optional search bar."""
    parts = [f"FPS: {fps:.1f}", f"View: {state.draw_mode}", f"Conf: {state.conf:.2f}"]
    if state.hires:
        parts.append("HIRES")
    if state.face_mesh:
        parts.append("FACE")
    if state.draw_mode == "scan":
        parts.append(f"Grid: {state.scan_spacing}px")
    if state.snapshot_active:
        if state.view_3d:
            parts.append("3D MESH (drag=orbit, wheel=zoom, 3=2D, R=reset, SPACE=resume)")
        else:
            parts.append("SNAPSHOT (3=3D Mesh, SPACE=resume)")
    elif state.search_classes:
        parts.append(f"SEARCH: {', '.join(state.search_classes)}")
    else:
        parts.append("AUTO")

    banner = " | ".join(parts)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(
        frame, banner, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1, cv2.LINE_AA
    )

    if state.show_profiler and profiler is not None:
        lines = profiler.hud_lines(dropped_frames)
        y = 46
        for line in lines:
            cv2.rectangle(frame, (6, y - 13), (265, y + 4), (15, 15, 15), -1)
            cv2.putText(
                frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 255, 180), 1, cv2.LINE_AA
            )
            y += 18

    if state.typing_search:
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 42), (w, h), (30, 30, 30), -1)
        prompt = f"Search classes (comma-separated, Enter=go, Esc=cancel): {state.search_buffer}_"
        cv2.putText(
            frame, prompt, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA
        )
    elif status_msg:
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 34), (w, h), (20, 20, 20), -1)
        cv2.putText(
            frame, status_msg, (10, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 1, cv2.LINE_AA
        )

    return frame


def draw_3d_scene(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    depth_m: np.ndarray,
    yaw: float = 0.35,
    pitch: float = -0.15,
    zoom: float = 1.0,
    spacing: int = 28,
    min_contour_area: int = 40,
) -> np.ndarray:
    """Render lifted 3D object meshes and sparse metric depth point cloud."""
    h, w = frame_bgr.shape[:2]
    canvas = np.full((h, w, 3), (18, 20, 26), dtype=np.uint8)

    step = 10
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    ys_flat, xs_flat = ys.ravel(), xs.ravel()
    z_bg = depth_m[ys_flat, xs_flat]
    f = float(max(w, h))
    bg_3d = np.column_stack([
        (xs_flat - w * 0.5) * z_bg / f,
        (ys_flat - h * 0.5) * z_bg / f,
        z_bg,
    ]).astype(np.float32)
    bg_colors = frame_bgr[ys_flat, xs_flat]

    center = np.array([0.0, 0.0, float(np.median(depth_m))], dtype=np.float32)
    bg_2d, bg_z = project_3d_to_2d(bg_3d, w, h, yaw, pitch, zoom, center_3d=center)
    for idx in np.argsort(-bg_z):
        if bg_z[idx] <= 0.1:
            continue
        px, py = int(bg_2d[idx, 0]), int(bg_2d[idx, 1])
        if 0 <= px < w and 0 <= py < h:
            c = bg_colors[idx]
            canvas[py, px] = (int(c[0]) // 2, int(c[1]) // 2, int(c[2]) // 2)

    tri_records: list[tuple[float, np.ndarray, tuple[int, int, int]]] = []
    label_records: list[tuple[float, int, int, str, tuple[int, int, int]]] = []

    for d in detections:
        key = d.track_id if d.track_id is not None else sum(map(ord, d.label))
        fade = max(0.2, min(1.0, float(d.alpha)))
        colour = tuple(int(c * fade) for c in colour_for(key))
        contours = contours_of(d.mask, min_area=min_contour_area)
        if not contours:
            continue
        tris_2d = mesh_triangles(d.mask, contours, spacing=spacing)
        if not tris_2d:
            continue

        verts_3d, tri_idx = lift_mesh_to_3d(tris_2d, depth_m, focal_length=f)
        pts_2d, zs = project_3d_to_2d(verts_3d, w, h, yaw, pitch, zoom, center_3d=center)

        for t in tri_idx:
            if np.any(zs[t] <= 0.1):
                continue
            tri_records.append((float(zs[t].mean()), pts_2d[t].astype(np.int32), colour))

        valid_z = zs > 0.1
        if np.any(valid_z):
            cx_2d, cy_2d = pts_2d[valid_z].mean(axis=0).astype(int)
            label_records.append(
                (float(zs[valid_z].mean()), cx_2d, cy_2d, f"{d.label} {d.confidence:.0%}", colour)
            )

    tri_records.sort(key=lambda r: -r[0])
    for mean_z, poly, colour in tri_records:
        shade = max(0.35, min(1.0, 2.2 / max(mean_z, 0.5)))
        fill_col = tuple(int(c * shade * 0.45) for c in colour)
        edge_col = tuple(int(c * shade) for c in colour)
        cv2.fillConvexPoly(canvas, poly, fill_col, cv2.LINE_AA)
        cv2.polylines(canvas, [poly], True, edge_col, 1, cv2.LINE_AA)

    for _, lx, ly, text, colour in sorted(label_records, key=lambda r: -r[0]):
        if 0 <= lx < w and 0 <= ly < h:
            cv2.putText(
                canvas, text, (lx, max(ly, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2, cv2.LINE_AA
            )

    return canvas
