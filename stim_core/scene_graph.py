"""Persistent 3D Scene Graph, spatial relations, semantic sanity, and Room-Diff Watchdog."""

from dataclasses import asdict, dataclass
import json
import os
import numpy as np


@dataclass
class SceneNode:
    """Confirmed object stored in 3D room coordinates."""

    track_id: int
    label: str
    centroid_xyz: tuple[float, float, float]
    extents_whd: tuple[float, float, float]
    confidence: float
    first_seen: float
    last_seen: float


@dataclass
class SceneEdge:
    """Spatial relationship between two SceneNodes."""

    subject_id: int
    predicate: str  # ON | UNDER | NEXT_TO | NEAR
    object_id: int


def semantic_sanity_check(label: str, height_above_floor_m: float | None) -> bool:
    """Suppress physically impossible detections based on height from the floor plane."""
    if height_above_floor_m is None:
        return True
    lbl = label.lower()
    if any(k in lbl for k in ("air conditioner", "ceiling", "fan")) and height_above_floor_m < 0.5:
        return False
    if any(k in lbl for k in ("chair", "stool", "bed", "trash can", "bucket")) and height_above_floor_m > 2.2:
        return False
    return True


class SceneGraph:
    """Lightweight 3D spatial memory with JSON persistence and Room-Diff Watchdog."""

    def __init__(self, persist_path: str = "scans/scene_graph.json") -> None:
        self.persist_path = persist_path
        self.nodes: dict[int, SceneNode] = {}
        self.edges: list[SceneEdge] = []
        self.baseline: dict[int, SceneNode] = {}

    def upsert(
        self,
        track_id: int,
        label: str,
        centroid_xyz: tuple[float, float, float],
        extents_whd: tuple[float, float, float],
        confidence: float,
        timestamp: float,
    ) -> SceneNode:
        existing = self.nodes.get(track_id)
        first_seen = existing.first_seen if existing is not None else timestamp
        node = SceneNode(
            track_id=track_id,
            label=label,
            centroid_xyz=tuple(float(v) for v in centroid_xyz),
            extents_whd=tuple(float(v) for v in extents_whd),
            confidence=float(confidence),
            first_seen=first_seen,
            last_seen=float(timestamp),
        )
        self.nodes[track_id] = node
        return node

    def infer_edges(self, near_dist_m: float = 0.8) -> list[SceneEdge]:
        """Infer ON, UNDER, NEXT_TO, and NEAR edges between active SceneNodes."""
        edges: list[SceneEdge] = []
        items = list(self.nodes.values())
        for i, a in enumerate(items):
            for b in items[i + 1 :]:
                pa = np.asarray(a.centroid_xyz, dtype=np.float64)
                pb = np.asarray(b.centroid_xyz, dtype=np.float64)
                dist = float(np.linalg.norm(pa - pb))
                if dist > near_dist_m:
                    continue
                horiz = float(np.hypot(pa[0] - pb[0], pa[2] - pb[2]))
                dy = float(pa[1] - pb[1])  # Y-up or camera-Y: check vertical separation
                if horiz < 0.35 and abs(dy) > 0.15:
                    if dy < 0:  # In camera Y-down, smaller Y is higher (ON)
                        edges.append(SceneEdge(a.track_id, "ON", b.track_id))
                        edges.append(SceneEdge(b.track_id, "UNDER", a.track_id))
                    else:
                        edges.append(SceneEdge(b.track_id, "ON", a.track_id))
                        edges.append(SceneEdge(a.track_id, "UNDER", b.track_id))
                elif dist < 0.45:
                    edges.append(SceneEdge(a.track_id, "NEXT_TO", b.track_id))
                else:
                    edges.append(SceneEdge(a.track_id, "NEAR", b.track_id))
        self.edges = edges
        return edges

    def query_label(self, label: str) -> list[SceneNode]:
        """Find nodes matching label, ordered most-recently-seen first."""
        q = label.strip().lower()
        matches = [n for n in self.nodes.values() if q in n.label.lower()]
        matches.sort(key=lambda n: -n.last_seen)
        return matches

    def capture_baseline(self) -> int:
        """Snapshot current nodes as the Room-Diff Watchdog baseline."""
        self.baseline = {tid: SceneNode(**asdict(n)) for tid, n in self.nodes.items()}
        return len(self.baseline)

    def diff_baseline(self, move_thresh_m: float = 0.15) -> dict[str, list[SceneNode]]:
        """Compare current nodes against baseline -> added, removed, moved (>15cm)."""
        added: list[SceneNode] = []
        removed: list[SceneNode] = []
        moved: list[SceneNode] = []

        for tid, cur in self.nodes.items():
            base = self.baseline.get(tid)
            if base is None:
                added.append(cur)
            else:
                d = float(np.linalg.norm(
                    np.asarray(cur.centroid_xyz) - np.asarray(base.centroid_xyz)
                ))
                if d > move_thresh_m:
                    moved.append(cur)

        for tid, base in self.baseline.items():
            if tid not in self.nodes:
                removed.append(base)

        return {"added": added, "removed": removed, "moved": moved}

    def save_json(self, path: str | None = None) -> None:
        target = path or self.persist_path
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        payload = {
            "nodes": [asdict(n) for n in self.nodes.values()],
            "edges": [asdict(e) for e in self.edges],
        }
        with open(target, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def load_json(self, path: str | None = None) -> None:
        target = path or self.persist_path
        if not os.path.exists(target):
            return
        with open(target, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.nodes = {
            int(n["track_id"]): SceneNode(
                track_id=int(n["track_id"]),
                label=str(n["label"]),
                centroid_xyz=tuple(n["centroid_xyz"]),
                extents_whd=tuple(n["extents_whd"]),
                confidence=float(n["confidence"]),
                first_seen=float(n["first_seen"]),
                last_seen=float(n["last_seen"]),
            )
            for n in payload.get("nodes", [])
        }
        self.edges = [
            SceneEdge(int(e["subject_id"]), str(e["predicate"]), int(e["object_id"]))
            for e in payload.get("edges", [])
        ]


def snap_contact_obbs(
    edges: list[SceneEdge],
    obbs_by_id: dict,
    y_up: bool = False,
    max_gap_m: float = 0.12,
) -> int:
    """Snap floating child OBBs flush onto parent top face using SceneGraph 'ON' edges."""
    snapped = 0
    for edge in edges:
        if edge.predicate != "ON":
            continue
        child = obbs_by_id.get(edge.subject_id)
        parent = obbs_by_id.get(edge.object_id)
        if child is None or parent is None:
            continue

        p_half_h = 0.5 * (float(parent.extents_cm[1]) / 100.0)
        c_half_h = 0.5 * (float(child.extents_cm[1]) / 100.0)
        if y_up:
            parent_top = float(parent.center_3d[1]) + p_half_h
            child_bot = float(child.center_3d[1]) - c_half_h
            gap = child_bot - parent_top
        else:
            # Camera Y-down: smaller Y is higher
            parent_top = float(parent.center_3d[1]) - p_half_h
            child_bot = float(child.center_3d[1]) + c_half_h
            gap = child_bot - parent_top

        if abs(gap) < max_gap_m:
            child.center_3d[1] -= gap
            child.corners_3d[:, 1] -= gap
            child.distance_m = float(np.linalg.norm(child.center_3d))
            snapped += 1
    return snapped
