"""Offline tool: build the reachability map of puzzle D's checkpoints (used by phase-2 planning).

Whether a checkpoint can be reached depends only on where the puzzle stands relative
to the robot: turning everything about the robot's base axis changes only joint 1
(which has +-170 deg of room). So per checkpoint the map is 2D:

    rho = the horizontal distance of the puzzle frame's origin from the robot's base axis
    psi = the puzzle's heading (its x axis) relative to the line from the robot to it

Reachable = the ring centre on the checkpoint, side B, some orientation of a reduced
grid (tilt 0 / 20 / 40 deg, the tilt direction every 45 deg, the roll every 30 deg),
the IK within the joint limits minus JOINT_MARGIN, and free in the soft model with the
puzzle at that pose (HOOP_MARGIN). The turntable and the base stand around the puzzle as
for a base centred on the axis (only the arm against the turntable is approximate).
Static: the puzzle's pose decides it. At most MAX_CLEARANCE_CHECKS collision checks per
cell (in-room poses that all collide beyond that: counted unreachable).

Usage:
    From the project root (final/)::

        uv run tools/build_reachability_map.py [--workers 6]

    Computes the map row by row (one rho per task) in a pool of --workers processes
    and writes data/reachability_map.npz (`common.paths.REACHABILITY_MAP`,
    loaded by `planning.reachability`): reachable[checkpoint, rho, psi] with the
    grids and the margins used.
"""
from __future__ import annotations

import argparse
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as a file: final/ on the import path (its packages)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths  # noqa: E402

RHO = np.round(np.arange(0.30, 0.75 + 1e-9, 0.01), 4)  # [m] puzzle distances from the base axis
PSI = np.deg2rad(np.arange(-180.0, 180.0, 10.0))  # [rad] puzzle headings
ENTRY, BEND_POINTS = 0.015, 3  # [m], count: the checkpoints' wire_path arguments
HOOP_MARGIN = 0.006  # [m] hoop-puzzle margin of the soft collision model
JOINT_MARGIN = np.deg2rad(5.5)  # [rad] kept from each joint limit
TILTS = np.deg2rad([0.0, 20.0, 40.0])  # [rad] ring tilts of the reduced orientation grid
DIRECTION_STEP = np.deg2rad(45.0)  # [rad] step of the tilt direction
ROLL_STEP = np.deg2rad(30.0)  # [rad] step of the roll
MAX_CLEARANCE_CHECKS = 60  # collision checks per cell before it counts as unreachable
OUT = paths.REACHABILITY_MAP


def cell_model(rho: float, psi: float):
    """Build a stopped turntable model whose puzzle origin is at (rho, 0) with heading psi.

    Args:
        rho: Distance of the puzzle frame's origin from the robot's base axis [m].
        psi: The puzzle's heading against the line from the robot to it [rad].

    Returns:
        The model (base centred on the axis, omega 0), evaluated at angle 0.
    """
    from common.contracts import TurntableModel
    zero = np.zeros(2)
    m0 = TurntableModel(axis_xy=zero, base_offset=zero, base_yaw=0.0, direction=1, omega=0.0)
    P = m0.puzzle_T(0.0)
    yaw = psi - np.arctan2(P[1, 0], P[0, 0])
    m1 = TurntableModel(axis_xy=zero, base_offset=zero, base_yaw=yaw, direction=1, omega=0.0)
    axis = np.array([rho, 0.0]) - m1.puzzle_T(0.0)[:2, 3]
    return TurntableModel(axis_xy=axis, base_offset=zero, base_yaw=yaw, direction=1,
                          omega=0.0)


def row(i_rho: int) -> np.ndarray:
    """Compute one row of the map (runs in a worker process).

    Args:
        i_rho: Index into RHO.

    Returns:
        reachable[k, i_psi] for every checkpoint k and heading.
    """
    from ctu_crs import CRS93
    from planning.soft_collision import SoftScene
    from planning.wire import wire_path
    kin = CRS93(tty_dev=None)
    path = wire_path(0, ENTRY, BEND_POINTS)
    orients = _orientations()
    out = np.zeros((len(path.frames), len(PSI)), bool)
    for j, psi in enumerate(PSI):
        model = cell_model(float(RHO[i_rho]), float(psi))
        scene = SoftScene(model, hoop_puzzle_margin=HOOP_MARGIN)
        for k in range(len(path.frames)):
            out[k, j] = _reachable(kin, scene, model.checkpoint_T(path, k, 0.0), orients)
    return out


def _orientations() -> list[tuple[float, float, float]]:
    """The reduced orientation grid: (roll, tilt, tilt direction) [rad]."""
    return [(roll, tilt, d) for tilt in TILTS
            for d in ([0.0] if tilt == 0 else np.arange(0.0, 2 * np.pi, DIRECTION_STEP))
            for roll in np.arange(-np.pi, np.pi, ROLL_STEP)]


def _reachable(kin, scene, F: np.ndarray, orients: list[tuple[float, float, float]]) -> bool:
    """Whether a checkpoint has a free IK solution within the reduced joint limits.

    Args:
        kin: The ctu_crs CRS93 (IK).
        scene: The soft collision scene with the puzzle at its pose.
        F: The checkpoint frame (4x4) in the robot frame.
        orients: The orientation grid (side B leads).

    Returns:
        True at the first free configuration; False when none is free or after
        MAX_CLEARANCE_CHECKS collision checks.
    """
    from common.hoop_pose import flange_target
    lo, hi = kin.q_min + JOINT_MARGIN, kin.q_max - JOINT_MARGIN
    checks = 0
    for roll, tilt, d in orients:
        for q in kin.ik(flange_target(F, float(roll), -1, float(tilt), float(d))):
            if not (np.all(q >= lo) and np.all(q <= hi)):
                continue
            checks += 1
            if scene.clearance(q, 0.0).free:
                return True
            if checks >= MAX_CLEARANCE_CHECKS:
                return False
    return False


def main() -> None:
    """Compute the map row by row in a process pool and write it."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6, help="worker processes (default 6)")
    args = ap.parse_args()
    t0 = time.monotonic()
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap(row, range(len(RHO)))):
            rows.append(r)
            print(f"rho {RHO[i]:.2f} m: {100 * r.all(axis=0).mean():5.1f} % of the headings "
                  f"reach every checkpoint ({time.monotonic() - t0:.0f} s)", flush=True)
    reachable = np.stack(rows, axis=1)  # (k, rho, psi)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, rho=RHO, psi=PSI, reachable=reachable,
                        hoop_margin=HOOP_MARGIN, joint_margin=JOINT_MARGIN, entry=ENTRY,
                        bend_points=BEND_POINTS)
    print(f"written {OUT} ({time.monotonic() - t0:.0f} s): {reachable.shape[0]} checkpoints x "
          f"{len(RHO)} distances x {len(PSI)} headings; every checkpoint reachable in "
          f"{100 * reachable.all(axis=0).mean():.1f} % of the cells")


if __name__ == "__main__":
    main()
