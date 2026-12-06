"""Puzzle D's centreline as a hand-measured profile, checked against the puzzle's mesh.

An early, independent description of the hoop's path along puzzle D (from the STEP
model and the drawing), kept for the scene viewer (simulation/viewer.py) and the tests
(the `puzzle_path` fixture). The planners use planning.wire instead, which lays the
same wire out analytically. The profile is in the puzzle frame (puzzle_D.urdf, the
STEP/drawing origin): x across the profile, y the 10 mm thickness of the bar, z up.
The hoop drawing gives a 62.4 mm inner ring diameter and 135 mm from the ring centre
to the mount. The ring is modelled as a torus (make_ring_mesh) and checked against
the puzzle's collision mesh with trimesh (FCL).

Usage:
    ::

        uv run final/planning/puzzle_path.py                # print the profile points
        uv run final/planning/puzzle_path.py --check-mesh   # + ring clearances at each point
        uv run final/planning/puzzle_path.py --json         # + frames and clearances as JSON

    Everything is printed to stdout; nothing is written.
"""

from __future__ import annotations

import argparse
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Sequence

import numpy as np
import trimesh

if __package__ in (None, ""):  # run as a file: final/ on the import path (its packages)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import MODELS as MODELS_DIR  # noqa: E402

# Puzzle D's centreline [mm], puzzle frame, measured from its STEP/drawing profile.
PROFILE_START = (100.0, 0.0, 155.0)  # mm, 15 mm past the open end (the entry)
TOP_END = (85.0, 0.0, 155.0)  # mm, the open end
ARC_CENTER_X = 35.0  # mm
ARC_CENTER_Z = 105.0  # mm
ARC_RADIUS = 50.0  # mm
ARC_SEGMENTS = 18  # straight pieces approximating the R50 quarter bend
BASE_STOP_Z = 20.0  # mm, the last point: keeps the hoop clear of the mounting foot
HOOP_INNER_DIAMETER = 62.4  # mm, the hoop drawing
HOOP_OUTER_DIAMETER = 67.2  # mm
HOOP_THICKNESS = 6.6  # mm
HOOP_RING_TO_MOUNT_DISTANCE = 135.0  # mm, ring centre to the mount (the drawing)

# puzzle_D.urdf is the source of truth for the frame and the collision mesh.
PUZZLE_URDF = MODELS_DIR / "puzzle_D.urdf"


def profile_points() -> list[tuple[float, float, float]]:
    """Returns the ring-centre points [mm] from the entry down the stem, puzzle frame."""
    points = [PROFILE_START, TOP_END, (ARC_CENTER_X, 0.0, ARC_CENTER_Z + ARC_RADIUS)]

    # Follow the R50 quarter bend from the top tangent to the vertical tangent.
    for index in range(1, ARC_SEGMENTS + 1):
        angle = math.pi / 2 + (math.pi / 2) * index / ARC_SEGMENTS
        points.append(
            (
                ARC_CENTER_X + ARC_RADIUS * math.cos(angle),
                0.0,
                ARC_CENTER_Z + ARC_RADIUS * math.sin(angle),
            )
        )

    # The lower 45-degree jog and stem follow the dimensions on drawing page 4.
    points.extend(
        [
            (-15.0, 0.0, 45.0),
            (0.0, 0.0, 30.0),
            (0.0, 0.0, 25.0),
            (0.0, 0.0, BASE_STOP_Z),
        ]
    )
    return points


def load_puzzle_mesh(urdf_path: str | Path = PUZZLE_URDF) -> trimesh.Trimesh:
    """Loads puzzle_D.urdf's collision mesh in the URDF (puzzle) frame.

    The URDF origin is the STEP/drawing origin and the STL is in millimetres,
    with a scale of 0.001. This function follows both values instead of
    hard-coding transformed coordinates.

    Args:
        urdf_path: The puzzle's URDF.

    Returns:
        The collision mesh, scaled to metres.

    Raises:
        ValueError: If the URDF has no collision mesh or no mesh filename.
    """
    urdf_path = Path(urdf_path)
    root = ET.parse(urdf_path).getroot()
    collision = root.find(".//collision/geometry/mesh")
    if collision is None:
        raise ValueError(f"No collision mesh in {urdf_path}")
    filename = collision.get("filename")
    if not filename:
        raise ValueError(f"No mesh filename in {urdf_path}")
    mesh_path = urdf_path.parent / filename
    mesh = trimesh.load(mesh_path, force="mesh")

    scale = collision.get("scale", "1 1 1")
    sx, sy, sz = (float(v) for v in scale.split())
    mesh.apply_scale([sx, sy, sz])
    return mesh


def checkpoint_frame(position_mm: tuple[float, float, float],
                     tangent_xyz: tuple[float, float, float]) -> np.ndarray:
    """Builds one checkpoint frame (z along the travel, x towards +y), in metres.

    Args:
        position_mm: Point on the centreline, puzzle frame [mm].
        tangent_xyz: Direction of travel (any length).

    Returns:
        The 4 x 4 frame, translation in [m].
    """
    z = np.asarray(tangent_xyz, dtype=float)
    z /= np.linalg.norm(z)
    x = np.array([0.0, 1.0, 0.0])
    x -= np.dot(x, z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = np.asarray(position_mm, dtype=float) * 0.001
    return T


def checkpoint_frames(points: Sequence[tuple[float, float, float]] | None = None
                      ) -> np.ndarray:
    """Builds the ring-centre checkpoint frames in the puzzle frame.

    The direction of travel at a point is the central difference of its neighbours.

    Args:
        points: Profile points [mm] (default profile_points()).

    Returns:
        The frames (N, 4, 4), translations in [m].
    """
    if points is None:
        points = profile_points()
    frames = []
    for index, point in enumerate(points):
        start = points[max(0, index - 1)]
        end = points[min(len(points) - 1, index + 1)]
        tangent = (np.asarray(end) - np.asarray(start))
        frames.append(checkpoint_frame(point, tuple(tangent)))
    return np.asarray(frames)


def make_ring_mesh(inner_diameter: float = HOOP_INNER_DIAMETER,
                   outer_diameter: float = HOOP_OUTER_DIAMETER,
                   thickness: float = HOOP_THICKNESS,
                   major_segments: int = 96,
                   minor_segments: int = 12) -> trimesh.Trimesh:
    """Makes the hoop's ring as a torus mesh [mm], local z along the ring axis.

    Args:
        inner_diameter: Inner diameter of the ring [mm].
        outer_diameter: Outer diameter of the ring [mm].
        thickness: Axial thickness [mm] (the torus tube is an ellipse this tall).
        major_segments: Segments around the ring.
        minor_segments: Segments around the tube.

    Returns:
        The mesh [mm].
    """
    inner_r = inner_diameter * 0.5
    outer_r = outer_diameter * 0.5
    major_r = (inner_r + outer_r) * 0.5
    tube_r = (outer_r - inner_r) * 0.5

    # Rectangular axial faces are represented by an annular tube swept around z.
    # This is an exact enough CAD surrogate for clearance and collision tests.
    vertices = []
    faces = []
    for i in range(major_segments):
        a = 2.0 * math.pi * i / major_segments
        ca, sa = math.cos(a), math.sin(a)
        for j in range(minor_segments):
            b = 2.0 * math.pi * j / minor_segments
            cb, sb = math.cos(b), math.sin(b)
            radius = major_r + tube_r * cb
            z = (thickness * 0.5) * sb
            vertices.append([radius * ca, radius * sa, z])
    for i in range(major_segments):
        ni = (i + 1) % major_segments
        for j in range(minor_segments):
            nj = (j + 1) % minor_segments
            a = i * minor_segments + j
            b = ni * minor_segments + j
            c = ni * minor_segments + nj
            d = i * minor_segments + nj
            faces.extend([[a, b, d], [b, c, d]])
    return trimesh.Trimesh(vertices=np.asarray(vertices), faces=np.asarray(faces),
                           process=True)


def ring_clearance_mm(point_mm: tuple[float, float, float],
                      tangent_xyz: tuple[float, float, float],
                      puzzle: trimesh.Trimesh) -> float:
    """Computes the least ring-puzzle distance at one checkpoint.

    Args:
        point_mm: Ring centre, puzzle frame [mm].
        tangent_xyz: Direction of travel (the ring's axis).
        puzzle: The puzzle's collision mesh [m].

    Returns:
        The distance [mm]; 0 means a collision.
    """
    ring = make_ring_mesh()
    ring.apply_scale(0.001)
    ring.apply_transform(checkpoint_frame(point_mm, tangent_xyz))
    ring_manager = trimesh.collision.CollisionManager()
    puzzle_manager = trimesh.collision.CollisionManager()
    ring_manager.add_object("ring", ring)
    puzzle_manager.add_object("puzzle", puzzle)
    if ring_manager.in_collision_other(puzzle_manager):
        return 0.0
    return float(ring_manager.min_distance_other(puzzle_manager) * 1000.0)


def path_clearances(points: Sequence[tuple[float, float, float]] | None = None,
                    puzzle: trimesh.Trimesh | None = None) -> np.ndarray:
    """Computes the ring-puzzle clearance at every profile point (as ring_clearance_mm).

    Args:
        points: Profile points [mm] (default profile_points()).
        puzzle: The puzzle's collision mesh [m] (default load_puzzle_mesh()).

    Returns:
        The clearances [m] (N,); 0 means a collision.
    """
    if points is None:
        points = profile_points()
    if puzzle is None:
        puzzle = load_puzzle_mesh()

    result = []
    ring_template = make_ring_mesh()
    p_manager = trimesh.collision.CollisionManager()
    p_manager.add_object("puzzle", puzzle)
    for index, point in enumerate(points):
        start = points[max(0, index - 1)]
        end = points[min(len(points) - 1, index + 1)]
        tangent = tuple(np.asarray(end) - np.asarray(start))
        ring = ring_template.copy()
        ring.apply_scale(0.001)
        ring.apply_transform(checkpoint_frame(point, tangent))
        r_manager = trimesh.collision.CollisionManager()
        r_manager.add_object("ring", ring)
        if r_manager.in_collision_other(p_manager):
            result.append(0.0)
        else:
            result.append(r_manager.min_distance_other(p_manager))
    return np.asarray(result)


def puzzle_path_contract(points: Sequence[tuple[float, float, float]] | None = None,
                         puzzle: trimesh.Trimesh | None = None):
    """Builds the profile as a contracts.PuzzlePath (frames and mesh clearances).

    Args:
        points: Profile points [mm] (default profile_points()).
        puzzle: The puzzle's collision mesh [m] (default load_puzzle_mesh()).

    Returns:
        The PuzzlePath, the last point final.
    """
    from common.contracts import PuzzlePath

    points = profile_points() if points is None else list(points)
    final_index = len(points) - 1
    frames = checkpoint_frames(points)
    clearances = path_clearances(points, puzzle)
    return PuzzlePath(frames=frames, clearance=clearances,
                      roll_limits=None, final_index=final_index)


def tangent_angle(points: Sequence[tuple[float, float, float]], index: int) -> float:
    """Returns the rotation about y [deg] that points the tool's z along the path tangent.

    Args:
        points: Profile points [mm].
        index: The point.
    """
    start = points[max(0, index - 1)]
    end = points[min(len(points) - 1, index + 1)]
    delta_x = end[0] - start[0]
    delta_z = end[2] - start[2]
    return math.degrees(math.atan2(delta_x, delta_z))


def print_path(points: Sequence[tuple[float, float, float]]) -> None:
    """Prints the profile points [mm] and the tool's angle about y at each."""
    print("Index     X mm     Y mm     Z mm   Tool-Z angle deg")
    for index, (x, y, z) in enumerate(points):
        angle = tangent_angle(points, index)
        print(f"{index:5d} {x:9.2f} {y:8.2f} {z:8.2f} {angle:16.2f}")


def main() -> None:
    """Prints the puzzle path, optionally with the mesh clearances (see Usage)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--urdf", default=str(PUZZLE_URDF),
                        help="puzzle URDF used for collision-mesh recreation")
    parser.add_argument("--check-mesh", action="store_true",
                        help="check every ring checkpoint against the puzzle mesh")
    parser.add_argument("--json", action="store_true",
                        help="print checkpoint frames and clearances as JSON")
    args = parser.parse_args()

    points = profile_points()
    print_path(points)
    if args.check_mesh or args.json:
        puzzle = load_puzzle_mesh(args.urdf)
        frames = checkpoint_frames(points)
        clearances = path_clearances(points, puzzle)
        print("\nPuzzle-frame checkpoints (metres):")
        for i, (frame, clearance) in enumerate(zip(frames, clearances)):
            xyz = frame[:3, 3]
            print(f"{i:5d}  xyz={xyz[0]: .6f} {xyz[1]: .6f} {xyz[2]: .6f}"
                  f"  clearance={clearance * 1000:7.2f} mm")
        if np.any(clearances <= 0.0):
            print("WARNING: ring intersection at checkpoint(s): "
                  + ", ".join(str(i) for i, d in enumerate(clearances) if d <= 0.0))
        if args.json:
            import json
            print(json.dumps({
                "urdf": str(Path(args.urdf)),
                "frames": frames.tolist(),
                "clearance_m": clearances.tolist(),
                "final_index": len(points) - 1,
            }, indent=2))


if __name__ == "__main__":
    main()