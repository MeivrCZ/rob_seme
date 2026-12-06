# CRS93 — variant D, the final code

A CRS93 robot threads a hoop over puzzle D while the puzzle spins on a turntable
(28 s per turn), in under 120 s from the program start, in both spin directions.
This folder is the whole working code of the team, tidied: one package per phase of
an attempt, plus the simulator, the lab tools and the model generators.

## How an attempt works

`run_solver.py` runs one attempt in three phases; each hands the next a dataclass
(`common/contracts.py`):

1. **Perception** (`perception/`): the camera images the base over a whole turn; the
   two ArUco markers give its position and heading; a circular orbit is fitted (axis,
   offset, period, direction, phase) → `PerceptionResult`. The camera tracker starts
   right after and keeps estimating the turntable's angle live.
2. **Planning** (`planning/`): the safety margins follow from the measured
   uncertainties; a precomputed reachability map rejects impossible placements in
   about a second; the hoop's path along the puzzle's wire is planned *backwards in
   time* from several end angles in parallel (binary subdivision into straight joint
   moves, each checked continuously against the turning puzzle in a soft box model);
   the plans that end within 120 s are queued robust-first, and an approach from
   `q_home` clear of the turning puzzle is added → `PlanningResult`.
3. **Execution** (`execution/`): the approach, a wait for the planned start angle
   (camera tracker), then the steps sent just in time from the robot's timing model,
   each corrected for the measured turntable angle by numerical IK.

The simulator (`simulation/`) is a drop-in for the `ctu_crs` robot interface with the
measured timing, a rendered camera and exact collisions; all development was done
against it before using the real station.

## Setup

Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync                    # the environment (ctu-crs, opencv, numba, trimesh, viser, ...)
uv sync --group cad        # only for tools/step2stl.py (CAD → STL)
```

The real robot needs the station PC (serial line and the Basler camera, through
`ctu_crs`). Everything else runs on any machine with the simulator.

## Running

All commands from the repository root. Every script has `--help` and a `Usage:`
section in its module docstring.

```bash
# a whole attempt in the simulator (3D viewer on http://localhost:8080)
uv run final/run_solver.py
uv run final/run_solver.py --seed 3 --direction -1         # another placement / spin direction
uv run final/run_solver.py --axis 0.487 0 --offset 0.02 0  # a chosen placement [m]
uv run final/run_solver.py --stop-after 2                  # perception + planning only
uv run final/run_solver.py --hold                          # keep the viewer open at the end

# the real robot (home it BY HAND first: no script ever homes it)
uv run final/run_solver.py --real --calibration final/data/calibration/<file>.json
uv run final/run_solver.py --real --calibration <file> --fitted   # with the lab-fitted table height

# the station: the lab session (all checks in order, recorded) and single checks
uv run final/lab/lab_session.py [--sim]
uv run final/lab/lab_check.py calibrate --sim              # dims, calibrate, timing, turntable, fov,
                                                           # waitpose, geometry, base, hoop, offset

# the scene viewer, the tests, the API documentation
uv run final/simulation/viewer.py
uv run pytest final/tests
bash final/docs/build_docs.sh                              # → final/docs/api/index.html
```

Each run writes its log, camera frames and `summary.json` to
`final/results/runs/<time>/`; the lab checks write to `final/results/lab/`, new
calibrations to `final/data/calibration/`.

## The tree

```
final/
  run_solver.py      the attempt: phase 1 -> 2 -> 3 (simulator by default, --real for the robot)
  common/            shared by every phase
    contracts.py       the data types handed between the phases (TurntableModel, Plan, ...)
    attempt.py         the attempt's time budget and thresholds (120 s, overheads, slack)
    paths.py           where every file is (models, data, results)
    runlog.py          the run's log and phase wrapper
    cell.py            the robot cell: table, cage, camera
    fitted.py          corrections fitted to the lab's checks (--fitted)
    placement.py       the task scene: turntable, base, puzzle; random placements
    hoop_pose.py       ring <-> flange, the orientation grid, flange targets
    hoop_targets.py    the hoop chain (flange -> ring), reference implementation
    ik.py              IK: analytical branches, numerical refinement, Jacobian
    se3.py             SE(3) log / exp / interpolation, rotations
    turntable_chain.py the turntable + base + puzzle as a one-joint robot (URDF chain)
  perception/        phase 1: images -> the turntable model; the camera tracker
    turntable_model.py phase 1 (measure the base over a whole turn, fit the orbit)
    aruco_block_detector.py, advanced_aruco.py   ArUco detection of the base
    homography.py      the camera calibration (3x4 DLT or a physical camera model)
    turntable_orbit.py measurements -> the orbit fit
    camera_phase_tracker.py  the turntable's angle from live images (phase 3)
    hoop_detection.py  the hoop in an image (calibration)
  planning/          phase 2: the plan
    plan_attempt.py    phase 2 (margins, reachability, planning in time, the plan queue)
    spinning.py        end angles planned in parallel, plans scored
    backward.py        the backward planner (binary subdivision along the wire)
    static_planner.py  the planner for a stopped turntable (RRT between checkpoints)
    approach.py        q_home -> the waiting pose, clear of the turning task
    moves.py           moves timed and checked continuously
    soft_collision.py  the soft collision model (boxes, margins)
    uncertainty.py     safety margins from the measured uncertainties
    reachability.py    the precomputed reachability map
    wire.py, puzzle_path.py  puzzle D's centreline and checkpoints
    selection.py, rrt.py
  execution/         phase 3: the execution
    execute_attempt.py phase 3 (the camera tracker frozen for the traversal, timing check)
    executor.py        sends the plan's steps just in time, corrected for the rotation
    timing.py          the robot's timing model
    correction.py      the target turned with the turntable (numerical IK)
  simulation/        the simulator (a drop-in for the real robot) and its viewer
    crs93_sim.py       CRS93Sim: motion, delays, camera, collision monitor
    sim_process.py     the simulator in its own process
    viewer.py          the Viser scene viewer
    camera.py, collision.py   the camera model / renderer, exact collisions
    diagnostics.py     the simulator's truth and the run diagnostics
    demo_sim.py, demo_camera.py
  lab/               the station: checks and measurements on the real robot
    lab_session.py     the whole lab session, recorded
    lab_check.py       the single checks (dims, calibrate, timing, turntable, fov,
                       waitpose, geometry, base, hoop, offset)
    measure_command_delay.py, log_motion.py, analyze_motion.py, camera_survey.py, analyze_survey.py
  tools/             offline generators: robot URDF, meshes, soft boxes, reachability map
  models/            URDFs and meshes (models/soft: the soft collision boxes)
  data/              calibrations, measured dimensions, the reachability map
  docs/              build_docs.sh (the API documentation from the docstrings; docs/api is generated)
  results/           what the scripts write (results/runs is not committed)
  tests/             pytest
```

## Frames and units

- SI units everywhere: metres, radians, seconds (docstrings give them in brackets:
  [m], [rad], [s], [px]); degrees only in logs and command-line options that say so.
- Robot base frame: x forward, y left, z up. In the camera image the robot is at the
  top, +y to the right and +x down.
- The turntable angle θ is measured counter-clockwise from above; `direction` is +1
  (CCW) or −1 (CW); `TurntableModel.theta_at(t)` gives it at a time
  (`time.monotonic()`).
- Configurations `q` are the 6 joint angles of the CRS93 as `ctu_crs` uses them.

## Conventions

- Packages import each other absolutely from `final/` (`from planning.wire import
  wire_path`); the scripts put `final/` on the import path themselves, so they run as
  plain files, and no module does any work when imported (the doc generator imports
  them all).
- Every file location comes from `common/paths.py`.
- Docstrings are Google style (`Args:`, `Returns:`, `Attributes:`), rendered by
  `docs/build_docs.sh`.
- The planner is deterministic (unless a wall-clock limit cuts a search short); the
  experiment switches that are off by default (e.g. `planning.backward.ANALYTIC_RING`)
  and the diagnostic hooks are documented where they are defined.
- The history (experiments, the planner's development, measurements) is in the team's
  notes, `Prokop/docs/` in the repository.
