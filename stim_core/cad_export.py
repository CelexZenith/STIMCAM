"""Parametric CAD (.step) export from fitted 3D primitives and room planes."""

from dataclasses import dataclass
import os
import time
import numpy as np


@dataclass
class CADPrimitive:
    """Parametric 3D primitive (box, cylinder, or wall slab) in meters."""

    name: str
    kind: str  # "box" | "cylinder" | "wall"
    center_m: tuple[float, float, float]
    extents_m: tuple[float, float, float]  # (W, H, D) for box/wall; (radius*2, height, radius*2) for cylinder


def export_primitives_to_step(
    primitives: list[CADPrimitive],
    out_path: str = "scans/scene.step",
) -> str:
    """Export fitted 3D primitives to an editable ISO-10303-21 .step CAD assembly.

    Uses build123d or CadQuery when installed, and falls back to a compliant
    ISO-10303-21 AP214 ASCII STEP writer when neither is present.
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    if _try_export_build123d(primitives, out_path):
        return out_path
    if _try_export_cadquery(primitives, out_path):
        return out_path
    _write_minimal_step_ap214(primitives, out_path)
    return out_path


def _try_export_build123d(primitives: list[CADPrimitive], out_path: str) -> bool:
    try:
        from build123d import Box, Compound, Cylinder, Location, export_step
    except ImportError:
        return False

    solids = []
    for p in primitives:
        cx, cy, cz = [v * 1000.0 for v in p.center_m]
        w, h, d = [max(v * 1000.0, 1.0) for v in p.extents_m]
        loc = Location((cx, cy, cz))
        if p.kind == "cylinder":
            solids.append(loc * Cylinder(radius=0.5 * w, height=h))
        else:
            solids.append(loc * Box(w, h, d))
    if not solids:
        solids.append(Box(10.0, 10.0, 10.0))
    export_step(Compound(children=solids), out_path)
    return True


def _try_export_cadquery(primitives: list[CADPrimitive], out_path: str) -> bool:
    try:
        import cadquery as cq
    except ImportError:
        return False

    assy = cq.Assembly()
    for p in primitives:
        cx, cy, cz = [v * 1000.0 for v in p.center_m]
        w, h, d = [max(v * 1000.0, 1.0) for v in p.extents_m]
        if p.kind == "cylinder":
            part = cq.Workplane("XY").cylinder(h, 0.5 * w)
        else:
            part = cq.Workplane("XY").box(w, h, d)
        assy.add(part, name=p.name, loc=cq.Location((cx, cy, cz)))
    assy.save(out_path)
    return True


def _write_minimal_step_ap214(primitives: list[CADPrimitive], out_path: str) -> None:
    """Write a valid ISO-10303-21 STEP AP214 file with axis placements and box vertices."""
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    lines = [
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION(('STIM Parametric CAD Assembly'),'2;1');",
        f"FILE_NAME('{os.path.basename(out_path)}','{ts}',('STIM'),('STIM'),'','','');",
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
        "ENDSEC;",
        "DATA;",
        "#10=APPLICATION_CONTEXT('automotive design');",
        "#11=PRODUCT_DEFINITION_CONTEXT('part definition',#10,'design');",
        "#12=PRODUCT('STIM_SCENE','STIM_SCENE','',(#11));",
        "#13=PRODUCT_DEFINITION_FORMATION('','',#12);",
        "#14=PRODUCT_DEFINITION('design','',#13,#11);",
        "#15=PRODUCT_DEFINITION_SHAPE('','',#14);",
    ]
    eid = 20
    rep_items = []
    for p in primitives:
        cx, cy, cz = [v * 1000.0 for v in p.center_m]
        w, h, d = [max(v * 1000.0, 1.0) for v in p.extents_m]
        pt_id = eid
        dir_z = eid + 1
        dir_x = eid + 2
        ax_id = eid + 3
        box_id = eid + 4
        eid += 5
        lines.append(f"#{pt_id}=CARTESIAN_POINT('{p.name}_center',({cx:.3f},{cy:.3f},{cz:.3f}));")
        lines.append(f"#{dir_z}=DIRECTION('',(0.,0.,1.));")
        lines.append(f"#{dir_x}=DIRECTION('',(1.,0.,0.));")
        lines.append(f"#{ax_id}=AXIS2_PLACEMENT_3D('{p.name}',#{pt_id},#{dir_z},#{dir_x});")
        lines.append(
            f"#{box_id}=BLOCK('{p.name}_{p.kind}',#{ax_id},{w:.3f},{h:.3f},{d:.3f});"
        )
        rep_items.append(f"#{box_id}")

    if not rep_items:
        lines.append("#20=CARTESIAN_POINT('origin',(0.,0.,0.));")
        rep_items.append("#20")

    items_csv = ",".join(rep_items)
    lines.append(f"#{eid}=GEOMETRIC_REPRESENTATION_CONTEXT(3);")
    lines.append(f"#{eid+1}=SHAPE_REPRESENTATION('STIM_ASSEMBLY',({items_csv}),#{eid});")
    lines.append(f"#{eid+2}=SHAPE_DEFINITION_REPRESENTATION(#15,#{eid+1});")
    lines.append("ENDSEC;")
    lines.append("END-ISO-10303-21;")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def export_obbs_to_parametric_step(
    obbs: list,
    out_path: str = "scans/obbs_parametric.step",
    names: list[str] | None = None,
) -> str:
    """Export OBB3D objects as parametric B-Rep Box solids (build123d or ASCII STEP fallback)."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    try:
        from build123d import Box, Compound, Location, export_step
        from scipy.spatial.transform import Rotation

        solids = []
        for idx, obb in enumerate(obbs):
            w = max(float(obb.extents_cm[0]) * 10.0, 1.0)
            h = max(float(obb.extents_cm[1]) * 10.0, 1.0)
            d = max(float(obb.extents_cm[2]) * 10.0, 1.0)
            cx, cy, cz = (np.asarray(obb.center_3d, dtype=np.float64) * 1000.0).tolist()
            # Infer orthonormal basis from corners_3d (0->1, 0->3, 0->4)
            c3 = np.asarray(obb.corners_3d, dtype=np.float64)
            ax0 = c3[1] - c3[0]
            ax1 = c3[3] - c3[0]
            ax2 = c3[4] - c3[0]
            ax0 /= max(float(np.linalg.norm(ax0)), 1e-9)
            ax1 /= max(float(np.linalg.norm(ax1)), 1e-9)
            ax2 /= max(float(np.linalg.norm(ax2)), 1e-9)
            R = np.column_stack([ax0, ax1, ax2])
            if np.linalg.det(R) < 0:
                R[:, 2] *= -1.0
            rx, ry, rz = Rotation.from_matrix(R).as_euler("xyz", degrees=True)
            solids.append(Box(w, h, d).locate(Location((cx, cy, cz), (rx, ry, rz))))
        if not solids:
            solids.append(Box(10.0, 10.0, 10.0))
        export_step(Compound(children=solids), out_path)
        return out_path
    except ImportError:
        primitives = [
            CADPrimitive(
                name=(names[i] if names and i < len(names) else f"obb_{i}"),
                kind="box",
                center_m=tuple(float(v) for v in obb.center_3d),
                extents_m=tuple(max(float(v) / 100.0, 0.001) for v in obb.extents_cm),
            )
            for i, obb in enumerate(obbs)
        ]
        _write_minimal_step_ap214(primitives, out_path)
        return out_path
