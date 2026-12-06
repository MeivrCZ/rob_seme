"""Hoop targets: where the flange must be to put the ring centre on a checkpoint.

Shared by phase 2 (planning.backward, planning.static_planner), the simulator's
diagnostics and the lab checks.

A checkpoint fixes only the ring centre (hoop.urdf's hoop_center). Its
orientation is free on a grid (orientation_grid): the ring axis' tilt away from
the direction of travel (in any direction) and the roll about the axis, for
one leading side of the hoop: face -1 = side B (axis against the travel, as
contract C13), face +1 = side A. candidates() gives every IK solution within
the joint limits over such a grid.

Example:
    ::

        F = flange_target(checkpoint, roll=0.3, face=-1, tilt=0.5, direction=1.0)
        qs, orients = candidates(kin, checkpoint, orientation_grid(), face=-1)
"""

from __future__ import annotations

import functools

import numpy as np

from common.placement import HOOP_MOUNT, MODELS, load_urdf

ROLL_STEP = np.deg2rad(15.0)  # rad, hoop roll grid
# Tilt of the ring axis away from the direction of travel, and the directions
# it may tilt in. A tilted ring's opening seen along the wire narrows with
# cos(tilt); past ~75 deg the 10 mm bar no longer fits (the collision check
# decides). The two faces stay separate: turning over would cut the bar.
TILTS = np.deg2rad(np.arange(0.0, 50.0 + 1e-9, 10.0))  # 0, 10, ..., 50 deg
TILT_DIRECTION_STEP = np.deg2rad(45.0)  # rad, the grid of tilt directions
FACES = (-1, 1)  # leading side of the hoop: -1 = side B (C13), +1 = side A
FACE_NAMES = {-1: "B", 1: "A"}  # face -> the side's name in logs


@functools.cache
def ring_in_flange() -> np.ndarray:
    """Return the ring centre frame (hoop.urdf's hoop_center) in the flange frame.

    Returns:
        The 4x4 transform flange -> ring centre [m] (cached; loaded from the URDFs).
    """
    robot = load_urdf(MODELS / "crs93.urdf")
    hoop = load_urdf(MODELS / "hoop.urdf")
    return (robot.get_transform("adapter_front", "flange") @ HOOP_MOUNT
            @ hoop.get_transform("hoop_center", "hoop_link"))


def _rx(a: float) -> np.ndarray:
    """Rotation about x by ``a`` [rad] as a 4x4 transform."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def _rz(a: float) -> np.ndarray:
    """Rotation about z by ``a`` [rad] as a 4x4 transform."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def orientation_grid(roll_step: float = ROLL_STEP, tilts: np.ndarray = TILTS,
                     direction_step: float = TILT_DIRECTION_STEP) -> np.ndarray:
    """Build the grid of ring orientations relative to a checkpoint.

    Tilt 0 has a single tilt direction (0); every other tilt is combined with every
    tilt direction. Rows come in the order tilt, tilt direction, roll (outer to inner).

    Args:
        roll_step: The roll grid's step [rad]; rolls run over [-pi, pi).
        tilts: The tilts of the ring axis from the direction of travel [rad].
        direction_step: The step of the tilt directions over [0, 2 pi) [rad].

    Returns:
        Array (N, 3) of rows (roll, tilt, tilt direction) [rad].
    """
    rows = []
    for tilt in tilts:
        directions = [0.0] if tilt == 0 else np.arange(0.0, 2 * np.pi, direction_step)
        for direction in directions:
            for roll in np.arange(-np.pi, np.pi, roll_step):
                rows.append((roll, tilt, direction))
    return np.array(rows)


def flange_target(checkpoint: np.ndarray, roll: float, face: int = -1, tilt: float = 0.0,
                  direction: float = 0.0) -> np.ndarray:
    """Return the flange pose that puts the ring centre on a checkpoint (robot frame).

    Args:
        checkpoint: Checkpoint frame (z = direction of travel).
        roll: Rotation of the ring about its own axis [rad].
        face: -1 side B leads (hoop -z along travel, C13); +1 side A leads.
        tilt: Angle between the ring axis and the (signed) direction of travel [rad].
        direction: Direction in the ring plane the axis tilts towards [rad].

    Returns:
        The 4x4 flange pose in the robot base frame.
    """
    flip = _rx(np.pi) if face == -1 else np.eye(4)
    tilted = _rz(direction) @ _rx(tilt) @ _rz(-direction)
    return checkpoint @ flip @ tilted @ _rz(roll) @ np.linalg.inv(ring_in_flange())


def candidates(kin, checkpoint: np.ndarray, orientations: np.ndarray, face: int = -1
               ) -> tuple[np.ndarray, np.ndarray]:
    """Return all IK solutions within the joint limits over an orientation grid.

    Args:
        kin: The kinematics (``ik`` and ``in_limits``, e.g. ctu_crs.CRS93).
        checkpoint: Checkpoint frame (z = direction of travel), robot base frame.
        orientations: Rows (roll, tilt, tilt direction) [rad] (orientation_grid).
        face: The leading side of the hoop (-1 = B, +1 = A).

    Returns:
        Configurations (M, 6) [rad] and their orientations (M, 3) (orientation_grid rows).
    """
    qs, found_orientations = [], []
    for orientation in orientations:
        roll, tilt, direction = (float(x) for x in orientation)
        for q in kin.ik(flange_target(checkpoint, roll, face, tilt, direction)):
            if kin.in_limits(q):
                qs.append(np.asarray(q, dtype=float))
                found_orientations.append(orientation)
    return np.array(qs).reshape(-1, 6), np.array(found_orientations).reshape(-1, 3)
