"""Puzzle D's wire and its checkpoints at a chosen granularity.

Phase 2 (planning): the geometry every planner follows, and the assignment's success
condition at the end of the wire. The wire is a 10 x 10 mm square bar. Its centreline lies in the puzzle frame's
x-z plane (measured on models/meshes/puzzle_D.stl, the same as the drawing):

* the top bar at z = 155 mm, from the open end at x = 85 mm to x = 35 mm
  (the path starts `entry` before the open end, outside the bar: default
  ENTRY_OUTSIDE; the planner moves it out until the robot can wait there
  clear of the volume the spinning puzzle sweeps);
* the R50 quarter bend, centre (35, 105) mm, down to vertical at x = -15 mm;
* the vertical run down to z = 45 mm;
* the 45 deg jog to x = 0 at z = 30 mm;
* the stem: the path ends END_BELOW_JOG below the jog (the whole jog is
  passed). There the ring must be lower than SUCCESS_HEIGHT above the pad
  (the base's top, PAD_TOP_Z), the assignment's success condition; the
  planner checks it for the final pose (end_pose_ok), and that the ring's
  lowest point stays END_MIN_BOTTOM above the pad.

Granularity: tier 0 has a checkpoint only at the segment ends (so the bend is
one move, its start and end); every next tier adds a checkpoint between each
pair of neighbours, half way along the wire. A segment has 2**tier + 1
checkpoints, the path len(SEGMENTS) * 2**tier + 1.

Checkpoint frames follow the contracts' convention: z along the direction of
travel, x along the puzzle frame's +y, y = z cross x. Where two straight
segments meet at an angle (the jog), z is the bisector of the two directions.

Example:
    ::

        path = wire_path(tier=2)        # contracts.PuzzlePath, puzzle frame
        segment_of(tier=2)              # segment of the move into each checkpoint
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.contracts import PuzzlePath

BAR_HALF = 0.005  # m, half the side of the square bar
RING_INNER_RADIUS = 0.030  # m, radius of the hoop's hole (CAD: models/meshes/hoop.stl)
# Radial clearance with the ring perpendicular to the wire: the bar's corner is
# its farthest point from the centreline.
RING_CLEARANCE = RING_INNER_RADIUS - BAR_HALF * np.sqrt(2)
ENTRY_OUTSIDE = 0.015  # m, the path starts this far before the open end
ENTRIES = (0.015, 0.03, 0.05, 0.08)  # m, entry distances tried before the open end (checkpoint 0)
OPEN_END_X = 0.085  # m
TOP_Z = 0.155  # m
ARC_CENTRE = np.array([0.035, 0.0, 0.105])  # m
ARC_RADIUS = 0.050  # m
JOG_TOP_Z = 0.045  # m
JOG_BOTTOM = np.array([0.0, 0.0, 0.030])  # m
END_BELOW_JOG = 0.005  # m, the path ends this far into the stem
END_Z = JOG_BOTTOM[2] - END_BELOW_JOG  # m
PAD_TOP_Z = 0.0006  # m, top of the base (the pad with the markers), puzzle frame (CAD)
SUCCESS_HEIGHT = 0.04  # m, the ring must end lower than this above the pad
# The ring's lowest point must end at least this high above the pad (at the lab on
# 2026-11-27 the real end poses came within a few mm of the base; touching the puzzle
# voids a run and the base may count as the puzzle). A flat ring at the end checkpoint is 17.8 or
# 24.4 mm above (the ring's thickness below or above hoop_center); each 15 deg of tilt
# lowers its rim by ~9 mm. Together with SUCCESS_HEIGHT it keeps the end nearly flat.
END_MIN_BOTTOM = 0.015  # m
# Measured with a caliper at the lab on 2026-11-27 (69.0 mm outer diameter); the CAD
# (hoop.stl) has 34.8 mm, which the collision model keeps.
RING_OUTER_RADIUS = 0.0345  # m
RING_THICKNESS = 0.0066  # m, the ring lies on the -z side of hoop_center


@dataclass(frozen=True)
class Line:
    """Straight segment from a to b, puzzle frame.

    Attributes:
        a: Start point (3,) [m].
        b: End point (3,) [m].
    """

    a: np.ndarray
    b: np.ndarray

    @property
    def length(self) -> float:
        """Length of the straight segment [m]."""
        return float(np.linalg.norm(self.b - self.a))

    def point(self, u: float) -> np.ndarray:
        """Returns the point [m] at the fraction u in [0, 1] of the length."""
        return self.a + u * (self.b - self.a)

    def tangent(self, u: float) -> np.ndarray:
        """Returns the unit direction of travel (the same for every fraction u)."""
        d = self.b - self.a
        return d / np.linalg.norm(d)


@dataclass(frozen=True)
class Arc:
    """Circular arc in the x-z plane of the puzzle frame.

    Attributes:
        centre: Centre (3,) [m].
        radius: Radius [m].
        angle_from: Angle of the start, from +x towards +z [rad].
        angle_to: Angle of the end, from +x towards +z [rad].
    """

    centre: np.ndarray
    radius: float
    angle_from: float
    angle_to: float

    @property
    def length(self) -> float:
        """Length of the arc [m]."""
        return float(abs(self.angle_to - self.angle_from) * self.radius)

    def _angle(self, u: float) -> float:
        """Returns the angle [rad] at the fraction u in [0, 1] of the arc."""
        return self.angle_from + u * (self.angle_to - self.angle_from)

    def point(self, u: float) -> np.ndarray:
        """Returns the point [m] at the fraction u in [0, 1] of the arc."""
        a = self._angle(u)
        return self.centre + self.radius * np.array([np.cos(a), 0.0, np.sin(a)])

    def tangent(self, u: float) -> np.ndarray:
        """Returns the unit tangent (direction of travel) at the fraction u in [0, 1]."""
        a = self._angle(u)
        sign = np.sign(self.angle_to - self.angle_from)
        return sign * np.array([-np.sin(a), 0.0, np.cos(a)])


def segments(entry: float = ENTRY_OUTSIDE) -> tuple[Line | Arc, ...]:
    """Lays out the wire's segments (top bar, bend, vertical run, jog, stem).

    Args:
        entry: Where the path starts, before the open end [m].

    Returns:
        The segments in the order of travel.
    """
    return (
        Line(np.array([OPEN_END_X + entry, 0.0, TOP_Z]),
             np.array([ARC_CENTRE[0], 0.0, TOP_Z])),                       # top bar
        Arc(ARC_CENTRE, ARC_RADIUS, np.pi / 2, np.pi),                     # the bend
        Line(np.array([ARC_CENTRE[0] - ARC_RADIUS, 0.0, ARC_CENTRE[2]]),
             np.array([ARC_CENTRE[0] - ARC_RADIUS, 0.0, JOG_TOP_Z])),      # vertical run
        Line(np.array([ARC_CENTRE[0] - ARC_RADIUS, 0.0, JOG_TOP_Z]), JOG_BOTTOM),  # jog
        Line(JOG_BOTTOM, np.array([0.0, 0.0, END_Z])),                     # stem
    )


SEGMENTS = segments()  # the segments with the default entry (ENTRY_OUTSIDE)
SEGMENT_NAMES = ("top bar", "bend", "vertical run", "jog", "stem")  # by segment index


def checkpoint_frame(position: np.ndarray, travel: np.ndarray) -> np.ndarray:
    """Builds a checkpoint frame (the contracts' convention) at a point of the wire.

    Args:
        position: Point on the centreline, puzzle frame (3,) [m].
        travel: Direction of travel (3,), any length (in the x-z plane).

    Returns:
        The 4 x 4 frame: z along the travel, x along the puzzle frame's +y.
    """
    z = travel / np.linalg.norm(travel)
    x = np.array([0.0, 1.0, 0.0])  # the path lies in the x-z plane
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, position
    return T


def wire_points(tier: int = 0, entry: float = ENTRY_OUTSIDE, bend_points: int | None = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Checkpoint positions and directions of travel at a granularity tier.

    Args:
        tier: 0 = only the segment ends; each tier halves every interval.
        entry: Where the path starts, before the open end [m].
        bend_points: Instead of tiers: only the segment ends, and this many
            checkpoints on the bend (its two ends included; e.g. 3 or 5).

    Returns:
        Positions [m] (N, 3), unit directions of travel (N, 3), and the
        segment index of each interval ending at checkpoint k (N,; -1 at 0).
    """
    assert tier >= 0, "tier must be >= 0"
    assert bend_points is None or bend_points >= 2, "the bend has at least its two ends"
    points, travel, segment = [], [], []
    segs = segments(entry)
    for k, seg in enumerate(segs):
        if bend_points is None:
            n = 2 ** tier
        else:
            n = bend_points - 1 if k == 1 else 1
        for j in range(0 if k == 0 else 1, n + 1):
            u = j / n
            t = seg.tangent(u)
            if j == n and k + 1 < len(segs):  # a joint: bisect when there is a corner
                t = t + segs[k + 1].tangent(0.0)
            points.append(seg.point(u))
            travel.append(t / np.linalg.norm(t))
            segment.append(-1 if (k == 0 and j == 0) else k)
    return np.array(points), np.array(travel), np.array(segment)


def wire_path(tier: int = 0, entry: float = ENTRY_OUTSIDE,
              bend_points: int | None = None) -> PuzzlePath:
    """Builds the PuzzlePath of puzzle D (checkpoint frames in the puzzle frame).

    Args:
        tier: Granularity tier (see wire_points).
        entry: Where the path starts, before the open end [m].
        bend_points: Instead of tiers, this many checkpoints on the bend (see wire_points).

    Returns:
        The path, with RING_CLEARANCE at every checkpoint and the last one final.
    """
    points, travel, _ = wire_points(tier, entry, bend_points)
    frames = np.array([checkpoint_frame(p, t) for p, t in zip(points, travel)])
    return PuzzlePath(frames=frames, clearance=np.full(len(frames), RING_CLEARANCE),
                      roll_limits=None, final_index=len(frames) - 1)


def segment_of(tier: int, bend_points: int | None = None) -> np.ndarray:
    """Returns the segment index of the move into each checkpoint (-1 for checkpoint 0).

    Args:
        tier: Granularity tier (see wire_points).
        bend_points: Instead of tiers, this many checkpoints on the bend.
    """
    return wire_points(tier, bend_points=bend_points)[2]


def ring_top_above_pad(ring: np.ndarray) -> float:
    """Height of the ring's highest point above the pad [m].

    Args:
        ring: Ring-centre frame (hoop_center) in the puzzle frame; the ring is
            the annulus around its z axis, from z = -RING_THICKNESS to 0.

    Returns:
        The height [m].
    """
    n = ring[:3, 2]
    top = (ring[2, 3] + max(0.0, -RING_THICKNESS * n[2])
           + RING_OUTER_RADIUS * np.sqrt(max(0.0, 1.0 - n[2] ** 2)))
    return float(top - PAD_TOP_Z)


def ring_bottom_above_pad(ring: np.ndarray) -> float:
    """Height of the ring's lowest point above the pad [m] (as ring_top_above_pad).

    Args:
        ring: Ring-centre frame (hoop_center) in the puzzle frame.

    Returns:
        The height [m].
    """
    n = ring[:3, 2]
    bottom = (ring[2, 3] + min(0.0, -RING_THICKNESS * n[2])
              - RING_OUTER_RADIUS * np.sqrt(max(0.0, 1.0 - n[2] ** 2)))
    return float(bottom - PAD_TOP_Z)


def end_pose_ok(ring: np.ndarray) -> bool:
    """Checks whether a final ring pose counts as the end of the task.

    The whole ring must be lower than SUCCESS_HEIGHT above the pad (the assignment's
    success condition) and no lower than END_MIN_BOTTOM (clear of the base).

    Args:
        ring: Ring-centre frame (hoop_center) in the puzzle frame.

    Returns:
        Whether the pose counts.
    """
    return ring_top_above_pad(ring) < SUCCESS_HEIGHT and ring_bottom_above_pad(ring) >= END_MIN_BOTTOM


def checkpoint_arclengths(tier: int = 0, entry: float = ENTRY_OUTSIDE,
                          bend_points: int | None = None) -> np.ndarray:
    """Returns the distance along the wire [m] of every checkpoint (as wire_points places them).

    Args:
        tier: Granularity tier (see wire_points).
        entry: Where the path starts, before the open end [m].
        bend_points: Instead of tiers, this many checkpoints on the bend.
    """
    segs = segments(entry)
    starts = np.concatenate(([0.0], np.cumsum([seg.length for seg in segs])))
    out = []
    for k, seg in enumerate(segs):
        n = (2 ** tier) if bend_points is None else (bend_points - 1 if k == 1 else 1)
        for j in range(0 if k == 0 else 1, n + 1):
            out.append(starts[k] + seg.length * j / n)
    return np.array(out)


def wire_frame_at(s: float, entry: float = ENTRY_OUTSIDE) -> np.ndarray:
    """Returns the checkpoint frame (the contracts' convention) at a distance along the wire.

    Args:
        s: Distance along the wire from the path's start [m] (clipped to the wire).
        entry: Where the path starts, before the open end [m].
    """
    segs = segments(entry)
    s = float(np.clip(s, 0.0, sum(seg.length for seg in segs)))
    for seg in segs:
        if s <= seg.length or seg is segs[-1]:
            u = min(1.0, s / seg.length)
            return checkpoint_frame(seg.point(u), seg.tangent(u))
        s -= seg.length
    raise AssertionError("unreachable")
