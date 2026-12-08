"""Runs the whole solver (variant D) phase by phase, on the simulator or the real robot.

Calls the phases in order and hands each one the previous phase's result
(common/contracts.py). Every phase prints what it produced and, on the simulator,
how far that is from the truth. The run stops at the first phase that fails, so the
output shows where the pipeline breaks.

    Phase 1  Turntable model   images -> BaseMeasurement -> TurntableModel
                               (perception/turntable_model.py)
    Phase 2  Plan              the wire's checkpoints planned backwards in time from
                               end angles in parallel, the plans queued, the approach
                               clear of the swept volume (planning/plan_attempt.py)
    Phase 3  Execution         the executor with the camera tracker, frozen for the
                               traversal (execution/execute_attempt.py)

The pipeline uses only the ctu_crs CRS93 interface (move_to_q, get_q,
grab_image, fk, ik, ...). The simulator runs standalone in its own process
(simulation/sim_process.py): the pipeline gets only its robot interface; the scene
setup and the Truth (the ground truth that judges the results,
simulation/diagnostics.py) belong to this runner, nothing in the pipeline uses
them. On the real robot, `--real` creates CRS93() instead and skips the truth checks.

Usage (from the repo root; the viewer runs on http://localhost:8080):

    uv run final/run_solver.py                                # the whole pipeline
    uv run final/run_solver.py --axis 0.487 0 --offset 0.02 0  # a chosen placement
    uv run final/run_solver.py --seed 3 --direction -1
    uv run final/run_solver.py --stop-after 2      # only perception + planning
    uv run final/run_solver.py -v                  # every detail on screen (always in log.txt)
    uv run final/run_solver.py --hold              # keep the viewer open at the end
    uv run final/run_solver.py --real --calibration final/data/calibration/<file>.json
    uv run final/run_solver.py --real --fitted ...  # with the lab-fitted corrections

Each run writes its log, the camera frames and a summary.json to
final/results/runs/<time>/.
"""

from __future__ import annotations

import time

T_SCRIPT = time.monotonic()  # the program starts: the assignment's 120 s count from here

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from ctu_crs import CRS93  # noqa: E402

from common.fitted import enable_from_argv  # noqa: E402  (final/ is this file's folder)

enable_from_argv()  # --fitted: before anything reads common.cell
from common import paths  # noqa: E402  (final/ is this file's folder: on the import path)
from common.attempt import PERCEPTION_SPAN, RUN_LIMIT  # noqa: E402
from common.cell import WORK_AREA_XY  # noqa: E402
from common.contracts import OMEGA  # noqa: E402
from common.runlog import Log, PhaseFailed, deg, phase  # noqa: E402
from execution.execute_attempt import execute_attempt, start_camera_tracker  # noqa: E402
from execution.robot_guard import GuardedRobot  # noqa: E402
from perception.homography import Homography  # noqa: E402
from perception.turntable_model import (calibration_sd, perceive_turntable,  # noqa: E402
                                        simulated_calibration)
from planning.plan_attempt import plan_attempt  # noqa: E402

RUNS = paths.RUNS


def parse_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The arguments; ``frames`` defaults to a whole turn (PERCEPTION_SPAN at
        ``--interval``).
    """
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0, help="random placement (simulator)")
    parser.add_argument("--direction", type=int, choices=(-1, 1), default=1,
                        help="spin direction (simulator): +1 CCW, -1 CW from above")
    parser.add_argument("--axis", type=float, nargs=2, metavar=("X", "Y"),
                        help="turntable axis [m] instead of the seed's placement (simulator)")
    parser.add_argument("--offset", type=float, nargs=2, metavar=("X", "Y"), default=(0.02, 0.0),
                        help="base offset from the axis [m] (with --axis)")
    parser.add_argument("--yaw", type=float, default=0.0, help="base yaw [deg] (with --axis)")
    parser.add_argument("--speed", type=float, default=0.5, help="relative robot speed")
    parser.add_argument("--tracker", choices=("camera", "fitted"), default="camera",
                        help="phase 3: the camera tracker or the fitted model alone")
    parser.add_argument("--frames", type=int, default=None,
                        help="images for phase 1 (default: a whole turn, PERCEPTION_SPAN "
                             "at --interval)")
    parser.add_argument("--interval", type=float, default=1.0, help="s between images")
    parser.add_argument("--stop-after", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--stop-before-traversal", action="store_true",
                        help="phase 3 without the traversal: the approach, the wait for the "
                             "start angle, then back along the approach to q_home (measures "
                             "EXEC_OVERHEAD; lab_session step 7)")
    parser.add_argument("--calibration", type=Path,
                        help="Homography JSON (default on the simulator: from its camera)")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--hold", action="store_true", help="keep the viewer open at the end")
    parser.add_argument("--real", action="store_true", help="the real robot")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="print every detail of planning and execution (they always go to "
                             "the run's log.txt)")
    parser.add_argument("--fitted", action="store_true",
                        help="the corrections fitted to the lab's checks (common/fitted.py: "
                             "the table 9.4 mm higher)")
    args = parser.parse_args()
    if args.real and args.calibration is None:
        parser.error("--real needs --calibration")
    if args.frames is None:  # a whole turn: the first and the last image a period apart
        args.frames = int(np.ceil(PERCEPTION_SPAN / args.interval - 1e-9)) + 1
    return args


def connect_real_robot():
    """Connect to the real CRS93, which must already stand at q_home (homed by hand).

    Returns:
        The initialised ``ctu_crs.CRS93`` with ``camera_delay`` set.

    Raises:
        SystemExit: The robot is more than 2 deg away from q_home in some joint.
    """
    robot = CRS93()
    robot.initialize(home=False)  # never home from a script
    robot = GuardedRobot(robot)  # the e-stop / cell door ends the run (execution/robot_guard.py)
    # ctu_crs.CRS93 has no camera_delay (the simulator's attribute): the measured
    # age of an image when grab_image returns (experiment E8 in the team's notes,
    # Prokop/docs/EXPERIMENTS.md in the repository).
    from simulation.crs93_sim import CAMERA_DELAY
    robot.camera_delay = CAMERA_DELAY
    if np.abs(robot.get_q() - robot.q_home).max() > np.deg2rad(2):
        raise SystemExit("the robot must stand at q_home (home it by hand first)")
    return robot


def start_simulator(args, log: Log, summary: dict):
    """Start the simulator in its own process with the placement spinning.

    The simulator's own start-up does not exist on the real robot, so ``t_base`` (the
    start of the 120 s) leaves it out.

    Args:
        args: The parsed command line (seed, axis/offset/yaw, direction, port).
        log: The run's log.
        summary: The run summary; the placement is written into it.

    Returns:
        ``(sim, robot, truth, t_base)``: the SimProcess, its robot interface, the Truth
        and the monotonic time [s] the 120 s count from.
    """
    from common.placement import Placement, TaskScene
    from simulation.diagnostics import Truth
    from simulation.sim_process import SimProcess
    t_sim = time.monotonic()
    sim = SimProcess(port=args.port)
    robot = sim.robot
    robot.initialize(home=False)
    placement = (TaskScene().random_placement(np.random.default_rng(args.seed), WORK_AREA_XY)
                 if args.axis is None else
                 Placement(np.array(args.axis), np.array(args.offset), np.deg2rad(args.yaw)))
    sim.set_placement(placement)
    sim.set_spin(args.direction * OMEGA)
    truth = Truth(sim, placement, args.direction)
    t_base = T_SCRIPT + (time.monotonic() - t_sim)
    log(f"Time: the simulator took {time.monotonic() - t_sim:.1f} s to start (not "
        f"counted in the {RUN_LIMIT:.0f} s); {t_sim - T_SCRIPT:.1f} s before it (imports)")
    log(f"Simulator: http://localhost:{args.port}; placement seed {args.seed}: turntable "
        f"{np.round(placement.turntable_xy, 3)}, base offset {np.round(placement.base_xy, 3)}, "
        f"yaw {deg(placement.base_yaw)}, spin {args.direction:+d}")
    summary["placement"] = {"turntable_xy": np.asarray(placement.turntable_xy).tolist(),
                            "base_xy": np.asarray(placement.base_xy).tolist(),
                            "base_yaw": float(placement.base_yaw)}
    return sim, robot, truth, t_base


def run_phases(args, robot, kin, calibration: Homography, truth, t_base: float, out: Path,
               log: Log, summary: dict) -> None:
    """Run the phases in order (up to ``--stop-after``).

    The camera tracker starts right after perception, so that it is ready by the
    execution.

    Args:
        args: The parsed command line.
        robot: The robot interface (real CRS93 or the simulator's proxy).
        kin: A CRS93 without a device, used for kinematics only.
        calibration: The camera calibration.
        truth: The simulator's Truth, or None on the real robot.
        t_base: Monotonic time [s] the 120 s count from.
        out: The run folder.
        log: The run's log.
        summary: The run summary; every phase records into it.

    Raises:
        PhaseFailed: A phase failed (the run stops there).
    """
    camera = None  # the camera tracker, started after perception
    try:
        with phase(log, "Phase 1: turntable model", summary) as rec:
            perception = perceive_turntable(robot, calibration, args.frames, args.interval,
                                            out, log, truth, rec)
        if args.stop_after >= 3 and args.tracker == "camera":
            camera = start_camera_tracker(robot, perception.model, calibration)
            log.detail("P3.1 early: the camera tracker started (it confirms the rotation while the "
                "plan is computed)")
        if args.stop_after >= 2:
            with phase(log, "Phase 2: plan", summary) as rec:
                planning = plan_attempt(kin, perception, calibration_sd(calibration),
                                        args.speed, log, rec, t_base)
        if args.stop_after >= 3:
            with phase(log, "Phase 3: execution", summary) as rec:
                execute_attempt(robot, perception.model, planning.plan, planning.path, log,
                                truth, rec, args.tracker, calibration, out, t_base, camera,
                                planning.prediction, args.stop_before_traversal)
                camera = None  # stopped by phase 3
    finally:
        if camera is not None:  # started, but phase 3 did not run (or stop it)
            with contextlib.suppress(Exception):
                camera.__exit__(None, None, None)


def main() -> None:
    """Run one attempt: the robot or the simulator, the phases, the summary."""
    args = parse_args()
    out = RUNS / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "log.txt", verbose=args.verbose)
    summary: dict = {"args": {k: str(v) for k, v in vars(args).items()}}
    if args.fitted:
        from common.cell import TABLE_Z
        from common.fitted import BASE_SHIFT
        log(f"--fitted: the lab-fitted corrections on (TABLE_Z {1000 * TABLE_Z:.1f} mm, "
            f"base position shifted by ({1000 * BASE_SHIFT[0]:+.0f}, {1000 * BASE_SHIFT[1]:+.0f}) mm)")
    log(f"Run folder: {out}")

    sim = truth = None
    t_base = T_SCRIPT  # the real robot: from the program start
    if args.real:
        robot = connect_real_robot()
    else:  # the simulator in its own process: only the robot interface for the pipeline
        sim, robot, truth, t_base = start_simulator(args, log, summary)
    kin = CRS93(tty_dev=None)  # kinematics for planning (no robot calls)
    calibration = (Homography.load(args.calibration) if args.calibration
                   else simulated_calibration())

    failed = None
    try:
        run_phases(args, robot, kin, calibration, truth, t_base, out, log, summary)
    except PhaseFailed as error:
        failed = str(error)
    except KeyboardInterrupt:  # Ctrl+C: recorded as such, not as "all phases ran"
        failed = "interrupted (Ctrl+C)"
    finally:
        summary["result"] = "stopped: " + failed if failed else "all phases ran"
        log(f"\n=== Result: {summary['result']} ===")
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        if truth is not None:
            truth.stop()
        if args.hold and sim is not None:
            with contextlib.suppress(EOFError, KeyboardInterrupt):
                input("Viewer still running; press Enter to quit. ")
        if sim is not None:
            sim.stop()


if __name__ == "__main__":
    main()
