"""Offline tool: fit the planner's soft collision model (boxes) to the models; writes models/soft/*_soft.urdf.

The planner never uses the exact meshes (those are the simulator's ground
truth). Its own model, planning.soft_collision, consists of boxes and the table
plane, fitted here once:

* Arm parts: one oriented bounding box per part in its link frame; parts in
  SPLIT are cut into slabs along their longest axis first (a box per slab).
* Hoop: the handle (everything beyond the hole, y > ring centre + hole
  radius) as HANDLE_SLABS boxes, the ring as RING_SECTORS boxes, each covering an
  angular sector of the annulus in its own radial/tangential frame.
* Turntable: two boxes rotated 45 deg against each other; the body lies in
  their INTERSECTION (an octagonal prism around the disc).
* Base: one box. Puzzle: the square bar from planning.wire's centreline (one
  box per straight segment, BEND_PIECES boxes for the R50 bend) and its foot.
* Cell: the cage walls, the camera rail, its post and the camera (boxes).

Every box contains its piece of the mesh (a box is convex, so containing the
vertices of the piece suffices; cut pieces include the cut points).
tests/test_soft_collision.py checks that the soft distances never exceed the exact
ones (the full validation, docs/notes/SOFT_COLLISION.md, was done with a development
script not included here).

Output: a soft URDF for each model, in models/soft/ (crs93_soft, hoop_soft, base_soft,
turntable_soft, puzzle_D_soft) with the same links and joints but no meshes:
every link's collision geometry is replaced by its boxes (<collision
name="..."><origin/><geometry><box/></geometry>). The exact models stay the
simulator's ground truth; these are read by planning.soft_collision only. The
cell (`common.cell`) gets cell_soft.urdf, one link "cell" in the robot base frame.
The turntable's two boxes are named intersect_*: the body lies in their
intersection (a URDF cannot say that).

Usage:
    From the project root (final/)::

        uv run tools/fit_soft_boxes.py

    Writes the six soft URDFs into models/soft/ (`common.paths.SOFT_MODELS`)
    and prints their names and the number of arm boxes. No arguments.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

if __package__ in (None, ""):  # run as a file: final/ on the import path (its packages)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths  # noqa: E402

from common.cell import cell_meshes  # noqa: E402
from simulation.collision import arm_parts  # noqa: E402
from common.placement import TaskScene, collision_meshes, load_urdf, MODELS  # noqa: E402
from planning.wire import ARC_CENTRE, ARC_RADIUS, BAR_HALF, OPEN_END_X, SEGMENTS  # noqa: E402

MODEL_DIR = paths.SOFT_MODELS  # a subfolder: the viewer's gallery and the model tests load models/*.urdf
SPLIT = {"link1": 2, "link2": 2, "link4": 3}  # parts cut into this many slabs
HANDLE_SLABS = 3  # the hoop handle, likewise
RING_SECTORS = 36  # boxes around the hoop's ring, 10 deg each
BEND_PIECES = 6  # boxes along the puzzle's R50 bend
PAD = 1e-4  # m, added to every half extent (numerical safety)
_Y = np.array([0.0, 1.0, 0.0])  # the puzzle frame's y: normal of the wire's plane


@dataclass
class SoftBox:
    """One collision box of a soft model.

    Attributes:
        name: The URDF <collision> name.
        T: Pose of the box centre (axes = columns) in its link frame, 4x4 nested list.
        half: Half extents along the box axes, PAD included [m].
    """

    name: str
    T: list
    half: list


def box(T: np.ndarray, half: np.ndarray, name: str) -> SoftBox:
    """Make a SoftBox, padding the half extents by PAD.

    Args:
        T: Pose (4x4) of the box centre (axes = columns) in its link frame.
        half: Half extents [m].
        name: The URDF <collision> name.

    Returns:
        The box.
    """
    return SoftBox(name=name, T=np.asarray(T).tolist(),
                   half=(np.asarray(half) + PAD).tolist())


def _pose(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Return the 4x4 transform of rotation @R and translation @t."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def _rot_z(a: float) -> np.ndarray:
    """3x3 rotation about z by @a [rad]."""
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def aabb_in(points: np.ndarray, R: np.ndarray, name: str) -> SoftBox:
    """Fit the smallest box with the axes @R (columns) around @points (frame coordinates) [m]."""
    local = points @ R
    lo, hi = local.min(axis=0), local.max(axis=0)
    return box(_pose(R, R @ ((lo + hi) / 2)), (hi - lo) / 2, name)


def obb(mesh: trimesh.Trimesh, name: str) -> SoftBox:
    """Return the oriented bounding box of a mesh piece as the box named @name."""
    b = mesh.bounding_box_oriented
    return box(b.primitive.transform, np.asarray(b.primitive.extents) / 2, name)


def slabs(mesh: trimesh.Trimesh, n: int) -> list[trimesh.Trimesh]:
    """Cut @mesh into @n slabs of equal length along its oriented box's longest axis."""
    b = mesh.bounding_box_oriented
    axis_index = int(np.argmax(b.primitive.extents))
    u = b.primitive.transform[:3, axis_index]
    c = b.primitive.transform[:3, 3]
    L = b.primitive.extents[axis_index]
    cuts = [c + u * (-L / 2 + k * L / n) for k in range(1, n)]
    pieces, rest = [], mesh
    for p in cuts:
        pieces.append(trimesh.intersections.slice_mesh_plane(rest, -u, p))
        rest = trimesh.intersections.slice_mesh_plane(rest, u, p)
    return pieces + [rest]


def hoop_boxes(mesh: trimesh.Trimesh) -> list[SoftBox]:
    """Fit the hoop's boxes: HANDLE_SLABS handle boxes and the ring sector boxes.

    Args:
        mesh: The hoop's mesh in the hoop_link frame.

    Returns:
        The boxes (hoop_link frame).
    """
    hoop = load_urdf(MODELS / "hoop.urdf")
    centre = hoop.get_transform("hoop_center", "hoop_link")[:3, 3]
    v = mesh.vertices - centre
    hole = float(np.min(np.linalg.norm(v[:, :2], axis=1)))
    cut = centre + np.array([0.0, hole, 0.0])
    handle = trimesh.intersections.slice_mesh_plane(mesh, [0, 1, 0], cut)
    ring = trimesh.intersections.slice_mesh_plane(mesh, [0, -1, 0], cut)
    out = [obb(piece, f"hoop_handle_{i}") for i, piece in enumerate(slabs(handle, HANDLE_SLABS))]
    step = 2 * np.pi / RING_SECTORS
    for k in range(RING_SECTORS):
        sector = _ring_sector_box(ring, centre, -np.pi + k * step, -np.pi + (k + 1) * step,
                                  f"hoop_ring_{k}")
        if sector is not None:
            out.append(sector)
    return out


def _ring_sector_box(ring: trimesh.Trimesh, centre: np.ndarray, a: float, b: float,
                     name: str) -> SoftBox | None:
    """Box around the angular sector a..b of the ring, in its radial/tangential frame.

    Args:
        ring: The ring part of the hoop mesh (hoop_link frame).
        centre: The ring centre.
        a: Start angle of the sector about z [rad].
        b: End angle [rad].
        name: Box name.

    Returns:
        The box, or None if the sector holds no part of the ring.
    """
    piece = trimesh.intersections.slice_mesh_plane(ring, [-np.sin(a), np.cos(a), 0], centre)
    piece = trimesh.intersections.slice_mesh_plane(piece, [np.sin(b), -np.cos(b), 0], centre)
    if len(piece.vertices) == 0:
        return None
    return aabb_in(piece.vertices, _rot_z((a + b) / 2), name)


def arm() -> tuple[dict[str, list[SoftBox]], list[SoftBox]]:
    """Fit the boxes of the robot's links and of the hoop.

    Returns:
        The robot's boxes by link (link frames) and the hoop's boxes (hoop_link frame).
    """
    _, parts = arm_parts()
    robot: dict[str, list[SoftBox]] = {}
    hoop: list[SoftBox] = []
    for link, name, mesh, _ in parts:
        if name == "hoop":
            hoop = hoop_boxes(mesh)  # in hoop_link; mounted at adapter_front @ HOOP_MOUNT
        elif name in SPLIT:
            robot[link] = [obb(p, f"{name}_{i}") for i, p in enumerate(slabs(mesh, SPLIT[name]))]
        else:
            robot[link] = [obb(mesh, name)]
    return robot, hoop


def turntable(task: TaskScene) -> list[SoftBox]:
    """Fit two boxes rotated 45 deg whose intersection contains the turntable (its frame)."""
    v = np.vstack([m.vertices for m in collision_meshes(task.turntable)])
    return [aabb_in(v, _rot_z(a), f"intersect_{k}") for k, a in enumerate((0.0, np.pi / 4))]


def base(task: TaskScene) -> list[SoftBox]:
    """Fit one box around the base (with its foam), base frame."""
    v = np.vstack([m.vertices for m in collision_meshes(task.base)])
    return [aabb_in(v, np.eye(3), "base")]


def puzzle(task: TaskScene) -> list[SoftBox]:
    """Fit the boxes of the square bar along planning.wire's centreline and of the foot (puzzle frame)."""
    out = _straight_bar_boxes() + _bend_boxes()
    mesh = trimesh.util.concatenate(collision_meshes(task.puzzle))
    foot = trimesh.intersections.slice_mesh_plane(mesh, [0, 0, -1], [0, 0, 0.0])
    out.append(aabb_in(foot.vertices, np.eye(3), "puzzle_foot"))
    return out


def _straight_bar_boxes() -> list[SoftBox]:
    """Return one box per straight segment of the bar (puzzle frame)."""
    out = []
    names = {0: "top bar", 2: "vertical run", 3: "jog", 4: "stem"}
    for k, name in names.items():
        seg = SEGMENTS[k]
        a, b = seg.a.copy(), seg.b.copy()
        if k == 0:
            a[0] = OPEN_END_X  # the bar ends at the open end
        if k == 4:
            b[2] = 0.0  # the stem reaches down into the foot
        d = (b - a) / np.linalg.norm(b - a)
        R = np.column_stack([d, _Y, np.cross(d, _Y)])
        # Extend by the half width at the joints (the mitred corners stay inside).
        ext = 0.0 if k == 0 else BAR_HALF
        lo = 0.0 if k == 0 else -ext
        pts = np.array([a + lo * d, b + BAR_HALF * d])
        half = [np.linalg.norm(pts[1] - pts[0]) / 2, BAR_HALF, BAR_HALF]
        out.append(box(_pose(R, (pts[0] + pts[1]) / 2), half,
                       f"puzzle_{name.replace(' ', '_')}"))
    return out


def _bend_boxes() -> list[SoftBox]:
    """Return BEND_PIECES boxes covering the R50 bend of the bar (puzzle frame)."""
    out = []
    arc = SEGMENTS[1]
    da = (arc.angle_to - arc.angle_from) / BEND_PIECES
    r_in, r_out = ARC_RADIUS - BAR_HALF, ARC_RADIUS + BAR_HALF
    for k in range(BEND_PIECES):
        m = arc.angle_from + (k + 0.5) * da
        u = np.array([np.cos(m), 0.0, np.sin(m)])  # radial
        t = np.array([-np.sin(m), 0.0, np.cos(m)])  # tangential
        lo_r = r_in * np.cos(abs(da) / 2)
        R = np.column_stack([u, _Y, np.cross(u, _Y)])
        half = [(r_out - lo_r) / 2, BAR_HALF, r_out * np.sin(abs(da) / 2)]
        # The third axis (u x y) is the tangent direction up to sign.
        assert abs(abs(np.cross(u, _Y) @ t) - 1) < 1e-9
        out.append(box(_pose(R, ARC_CENTRE + u * (lo_r + r_out) / 2), half,
                       f"puzzle_bend_{k}"))
    return out


def rpy(R: np.ndarray) -> tuple[float, float, float]:
    """Return the URDF roll, pitch, yaw [rad] of a rotation @R (R = Rz(yaw) Ry(pitch) Rx(roll))."""
    pitch = np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0]))
    if np.hypot(R[0, 0], R[1, 0]) < 1e-12:  # gimbal lock: put it all in the yaw
        return 0.0, float(pitch), float(np.arctan2(-R[0, 1], R[1, 1]))
    return (float(np.arctan2(R[2, 1], R[2, 2])), float(pitch),
            float(np.arctan2(R[1, 0], R[0, 0])))


def _num(values) -> str:
    """Format the numbers @values for a URDF attribute, 9 significant digits."""
    return " ".join(f"{float(v):.9g}" for v in values)


def collision_box(b: SoftBox) -> ET.Element:
    """Build the <collision name=...><origin/><geometry><box/></geometry></collision> element of @b."""
    T = np.array(b.T)
    c = ET.Element("collision", name=b.name)
    ET.SubElement(c, "origin", xyz=_num(T[:3, 3]), rpy=_num(rpy(T[:3, :3])))
    g = ET.SubElement(c, "geometry")
    ET.SubElement(g, "box", size=_num(2 * np.array(b.half)))
    return c


def write_soft_urdf(source: Path | None, name: str, boxes: dict[str, list[SoftBox]]) -> Path:
    """Copy a URDF's links and joints, replacing all geometry by the boxes.

    Args:
        source: The exact model (None: a new robot with the given links only).
        name: Output file stem.
        boxes: Boxes by link name, in that link's frame.

    Returns:
        The written file.
    """
    root = _robot_element(source, name, boxes)
    for link in root.iter("link"):
        for child in list(link):
            if child.tag in ("visual", "collision", "inertial"):
                link.remove(child)
        for b in boxes.get(link.get("name"), []):
            link.append(collision_box(b))
    missing = set(boxes) - {link.get("name") for link in root.iter("link")}
    assert not missing, f"no such links in {source}: {missing}"
    ET.indent(root)
    MODEL_DIR.mkdir(exist_ok=True)
    out = MODEL_DIR / f"{name}.urdf"
    note = (f" {name}: soft collision boxes for the solver (planning.soft_collision),\n"
            f"     generated by tools/fit_soft_boxes.py"
            f"{' from ' + source.name if source else ''}; do not edit by hand. ")
    out.write_text('<?xml version="1.0"?>\n<!--' + note + "-->\n"
                   + ET.tostring(root, encoding="unicode") + "\n")
    return out


def _robot_element(source: Path | None, name: str, boxes: dict[str, list[SoftBox]]
                   ) -> ET.Element:
    """Return the <robot> of the source URDF renamed, or a new one with just the boxes' links."""
    if source is None:
        root = ET.Element("robot", name=name)
        for link in boxes:
            ET.SubElement(root, "link", name=link)
    else:
        root = ET.parse(source).getroot()
        root.set("name", name)
    return root


def main() -> None:
    """Fit the boxes of every model and the cell, and write the soft URDFs."""
    task = TaskScene()
    robot, hoop = arm()
    written = [
        write_soft_urdf(MODELS / "crs93.urdf", "crs93_soft", robot),
        write_soft_urdf(MODELS / "hoop.urdf", "hoop_soft", {"hoop_link": hoop}),
        write_soft_urdf(MODELS / "base.urdf", "base_soft", {"base_link": base(task)}),
        write_soft_urdf(MODELS / "turntable.urdf", "turntable_soft",
                        {"turntable_link": turntable(task)}),
        write_soft_urdf(MODELS / "puzzle_D.urdf", "puzzle_D_soft",
                        {"puzzle_D_link": puzzle(task)}),
        write_soft_urdf(None, "cell_soft", {"cell": [
            aabb_in(m.vertices, _axes(m), name) for name, m in cell_meshes().items()]}),
    ]
    n = sum(len(b) for b in robot.values()) + len(hoop)
    print(f"wrote {', '.join(p.name for p in written)} ({n} arm boxes)")


def _axes(mesh: trimesh.Trimesh) -> np.ndarray:
    """Return the axes (columns) of a box mesh (its oriented bounding box is the box itself)."""
    return mesh.bounding_box_oriented.primitive.transform[:3, :3]


if __name__ == "__main__":
    main()
