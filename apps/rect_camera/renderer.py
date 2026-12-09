"""Single-rectangle CAD and 3D OBB wireframe renderer with One-Euro filtering."""

import cv2
import numpy as np
from apps.rect_camera.controls import AppState
from apps.rect_camera.obb3d import fit_object_obb
from apps.rect_camera.rect_geometry import cad_brackets, oriented_rect
from stim_core.calibration import CameraIntrinsics, default_intrinsics, project_points
from stim_core.depth import estimate_distance_m
from stim_core.filters import TrackFilter
from stim_core.profiler import StageProfiler
from stim_core.types import Detection


def colour_for(key: int) -> tuple[int, int, int]:
    """Return a deterministic bright BGR colour for a track ID or label key."""
    rng = np.random.default_rng(abs(key))
    return tuple(int(v) for v in rng.integers(90, 256, 3))


def draw_occluded_edge(
    out: np.ndarray,
    p1_2d: tuple[float, float],
    p2_2d: tuple[float, float],
    z1: float,
    z2: float,
    depth_m: np.ndarray,
    colour: tuple[int, int, int],
    eps: float = 0.08,
    steps: int = 16,
) -> None:
    """Draw a 3D wireframe edge solid when visible and dashed/faded when occluded."""
    h, w = depth_m.shape[:2]
    dim = tuple(max(30, int(c * 0.45)) for c in colour)
    for i in range(steps):
        t0 = i / float(steps)
        t1 = (i + 1) / float(steps)
        u0 = p1_2d[0] * (1.0 - t0) + p2_2d[0] * t0
        v0 = p1_2d[1] * (1.0 - t0) + p2_2d[1] * t0
        u1 = p1_2d[0] * (1.0 - t1) + p2_2d[0] * t1
        v1 = p1_2d[1] * (1.0 - t1) + p2_2d[1] * t1
        zm = 0.5 * (z1 * (1.0 - t0) + z2 * t0 + z1 * (1.0 - t1) + z2 * t1)
        um = int(np.clip(0.5 * (u0 + u1), 0, w - 1))
        vm = int(np.clip(0.5 * (v0 + v1), 0, h - 1))
        z_scene = float(depth_m[vm, um])
        occluded = z_scene > 0.05 and zm > z_scene + eps
        if occluded:
            if i % 2 == 0:
                cv2.line(out, (int(u0), int(v0)), (int(u1), int(v1)), dim, 1, cv2.LINE_AA)
        else:
            cv2.line(out, (int(u0), int(v0)), (int(u1), int(v1)), colour, 2, cv2.LINE_AA)


def draw(
    frame: np.ndarray,
    detections: list[Detection],
    mode: str = "both",
    depth_m: np.ndarray | None = None,
    intr: CameraIntrinsics | None = None,
    plane_normal: np.ndarray | None = None,
    track_filters: dict[int, TrackFilter] | None = None,
    timestamp_s: float = 0.0,
    min_contour_area: int = 40,
    orientations: dict | None = None,
) -> np.ndarray:
    """Render filtered single CAD rectangles or 3D OBB wireframes with metric labels."""
    out = frame.copy()
    h_img, w_img = frame.shape[:2]
    max_area = int(0.85 * h_img * w_img)
    if intr is None:
        intr = default_intrinsics(w_img, h_img)

    for d in detections:
        ys, xs = np.nonzero(d.mask)
        if len(xs) == 0 or len(xs) > max_area:
            continue

        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        w, h = x1 - x0, y1 - y0
        if w * h < min_contour_area:
            continue

        key = d.track_id if d.track_id is not None else sum(map(ord, d.label))
        fade = max(0.2, min(1.0, float(d.alpha)))
        colour = tuple(int(c * fade) for c in colour_for(key))
        dim_colour = tuple(max(30, int(c * 0.55)) for c in colour)
        dist_m = estimate_distance_m(d.mask, depth_m)

        if mode == "3d_obb" and depth_m is not None:
            obb = fit_object_obb(d.mask, depth_m, intr, plane_normal=plane_normal)
            if obb is not None:
                pts_2d = project_points(obb.corners_3d, intr)
                zs = obb.corners_3d[:, 2]
                for i0, i1 in obb.edges:
                    draw_occluded_edge(
                        out,
                        (float(pts_2d[i0, 0]), float(pts_2d[i0, 1])),
                        (float(pts_2d[i1, 0]), float(pts_2d[i1, 1])),
                        float(zs[i0]),
                        float(zs[i1]),
                        depth_m,
                        colour,
                    )
                ew, eh, ed = obb.extents_cm
                if orientations is not None and d.track_id is not None and d.track_id in orientations:
                    _draw_orientation_gizmo(out, obb.center_3d, orientations[d.track_id], intr)
                text = f"{d.label.upper()} {d.confidence:.0%} | {ew:.0f}x{eh:.0f}x{ed:.0f}cm | {obb.distance_m:.2f}m"
                _draw_badge(out, x0, y0, text, colour)
                continue

        if mode in ("axis", "both"):
            cv2.rectangle(out, (x0, y0), (x1, y1), dim_colour, 1)
            if w > 14 and h > 14:
                cv2.rectangle(out, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3), dim_colour, 1)
            for p1, p2 in cad_brackets(x0, y0, w, h):
                cv2.line(out, p1, p2, colour, 2)

        if mode in ("oriented", "both"):
            orient = oriented_rect(d.mask, min_area=min_contour_area)
            if orient is not None:
                _box, (cx, cy), (rw, rh), angle = orient
                if track_filters is not None and d.track_id is not None and timestamp_s > 0.0:
                    tf = track_filters.setdefault(d.track_id, TrackFilter())
                    cx, cy, rw, rh, angle, dist_m = tf.update(
                        timestamp_s, cx, cy, rw, rh, angle, dist_m
                    )
                box = cv2.boxPoints(((cx, cy), (rw, rh), angle)).astype(np.int32)
                cv2.polylines(out, [box], True, colour, 2 if mode == "oriented" else 1, cv2.LINE_AA)
                icx, icy = int(cx), int(cy)
                cv2.line(out, (icx - 6, icy), (icx + 6, icy), colour, 1)
                cv2.line(out, (icx, icy - 6), (icx, icy + 6), colour, 1)

        dist_str = f" | {dist_m:.2f}m" if dist_m is not None else ""
        text = f"{d.label.upper()} {d.confidence:.0%}{dist_str}"
        _draw_badge(out, x0, y0, text, colour)

    return out


def _draw_orientation_gizmo(
    out: np.ndarray,
    center_3d: np.ndarray,
    orient,
    intr: CameraIntrinsics,
    axis_len_m: float = 0.12,
) -> None:
    """Render local (X, Y, Z) gizmo and canonical front-facing normal arrow on 3D CAD prism."""
    axes = orient.axes_matrix  # columns: X_right, Y_up, Z_front
    pts_3d = np.vstack(
        [
            center_3d[None, :],
            center_3d[None, :] + axes[:, 0][None, :] * axis_len_m,
            center_3d[None, :] + axes[:, 1][None, :] * axis_len_m,
            center_3d[None, :] + axes[:, 2][None, :] * (axis_len_m * 1.4),
        ]
    )
    pts_2d = project_points(pts_3d, intr)
    c_pt = (int(pts_2d[0, 0]), int(pts_2d[0, 1]))
    # X=Red, Y=Green, Z(front)=Cyan arrow
    cv2.line(out, c_pt, (int(pts_2d[1, 0]), int(pts_2d[1, 1])), (60, 60, 255), 2, cv2.LINE_AA)
    cv2.line(out, c_pt, (int(pts_2d[2, 0]), int(pts_2d[2, 1])), (60, 255, 60), 2, cv2.LINE_AA)
    cv2.arrowedLine(
        out, c_pt, (int(pts_2d[3, 0]), int(pts_2d[3, 1])), (255, 220, 40), 2, cv2.LINE_AA, tipLength=0.25
    )


def _draw_badge(
    out: np.ndarray,
    x0: int,
    y0: int,
    text: str,
    colour: tuple[int, int, int],
) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    ty = max(y0 - 7, th + 38)
    cv2.rectangle(out, (x0, ty - th - 5), (x0 + tw + 8, ty + 4), (18, 18, 18), -1)
    cv2.rectangle(out, (x0, ty - th - 5), (x0 + tw + 8, ty + 4), colour, 1)
    cv2.putText(out, text, (x0 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.46, colour, 1, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    fps: float,
    state: AppState,
    status_msg: str = "",
    profiler: StageProfiler | None = None,
    dropped_frames: int = 0,
) -> np.ndarray:
    """Draw FPS, rectangle mode, distance toggle, profiler HUD (P), and search bar."""
    parts = [
        f"FPS: {fps:.1f}",
        f"Rect: {state.draw_mode}",
        f"Dist: {'ON' if state.show_distance else 'OFF'}",
        f"Conf: {state.conf:.2f}",
    ]
    if state.hires:
        parts.append("HIRES")
    if state.snapshot_active:
        parts.append("SNAPSHOT (SPACE to resume)")
    elif state.search_classes:
        parts.append(f"SEARCH: {', '.join(state.search_classes)}")
    else:
        parts.append("AUTO")

    banner = " | ".join(parts)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 32), (18, 18, 18), -1)
    cv2.putText(
        frame, banner, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1, cv2.LINE_AA
    )

    if state.show_profiler and profiler is not None:
        y = 44
        for line in profiler.hud_lines(dropped_frames):
            cv2.rectangle(frame, (6, y - 13), (265, y + 4), (15, 15, 15), -1)
            cv2.putText(
                frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 255, 180), 1, cv2.LINE_AA
            )
            y += 18

    if state.typing_search:
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 40), (w, h), (25, 25, 25), -1)
        prompt = f"Search classes (comma-separated, Enter=go, Esc=cancel): {state.search_buffer}_"
        cv2.putText(
            frame, prompt, (10, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA
        )
    elif status_msg:
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 32), (w, h), (18, 18, 18), -1)
        cv2.putText(
            frame, status_msg, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 1, cv2.LINE_AA
        )

    return frame
