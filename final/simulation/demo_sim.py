"""Smoke test of the simulated CRS93: joint moves, a square traced by the flange (IK), back home.

Part of the simulator. It homes the robot (hard home, then q_home), queues a few joint
moves, traces a 20 x 20 cm square in front of the robot with the flange orientation of
q_home, and returns to q_home. It writes nothing.

Usage:
    From the project root (final/)::

        uv run simulation/demo_sim.py     # open http://localhost:8080, press Enter

Uses only the ctu_crs CRS93 interface, so swapping the robot line in main() runs it
on the real robot (which then homes: start from a safe pose).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as a file: final/ on the import path (its packages)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.crs93_sim import CRS93Sim  # noqa: E402


def main() -> None:
    """Run the smoke test: home, joint moves, the square, back to q_home."""
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    robot = CRS93Sim()  # on the real robot: from ctu_crs import CRS93; robot = CRS93()
    input("Open the viewer, then press Enter to start ")

    robot.initialize()  # hard home (q = 0 joint group by group), then q_home
    print("homed, q [deg]:", np.rad2deg(robot.get_q()).round(1))

    # Joint moves; queued moves run one after another.
    for dq_deg in ([45, 0, 0, 0, 0, 0], [-45, 15, 0, 0, 0, 0], [0, 0, 0, 90, 0, 0]):
        robot.move_to_q(robot.q_home + np.deg2rad(dq_deg))
    robot.move_to_q(robot.q_home)
    robot.wait_for_motion_stop()

    # Square 20 x 20 cm in front of the robot, flange orientation of q_home.
    T = robot.fk(robot.q_home)
    centre = T[:3, 3] + [0.05, 0.0, -0.15]
    q = robot.q_home
    for dy, dz in [(0.1, 0.1), (-0.1, 0.1), (-0.1, -0.1), (0.1, -0.1), (0.1, 0.1)]:
        T[:3, 3] = centre + [0.0, dy, dz]
        solutions = [s for s in robot.ik(T) if robot.in_limits(s)]
        if not solutions:
            raise SystemExit(f"unreachable flange position {T[:3, 3].round(3)}")
        q = min(solutions, key=lambda s: np.linalg.norm(s - q))  # closest to the last one
        robot.move_to_q(q)
    robot.wait_for_motion_stop()
    print("square done, flange [m]:", robot.fk(robot.get_q())[:3, 3].round(3))

    robot.move_to_q(robot.q_home)
    robot.wait_for_motion_stop()
    robot.close()


if __name__ == "__main__":
    main()
