# CRS93 — variant D, the final code

A CRS93 robot threads a hoop over puzzle D while the puzzle spins on a turntable
(28 s per turn), in under 120 s from the program start. This folder is the whole
working code of the team, tidied: one package per phase of an attempt, plus the
simulator, the lab tools and the model generators.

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
    placement.py       the task scene: turntable, base, puzzle; random placements
    hoop_pose.py       ring <-> flange, the orientation grid, flange targets
    hoop_targets.py    the hoop chain (flange -> ring)
    ik.py              IK: analytical branches, numerical refinement, Jacobian
    se3.py             SE(3) log / exp / interpolation, rotations
    turntable_chain.py the turntable + base + puzzle as a one-joint robot (URDF chain)
  perception/        phase 1: images -> the turntable model; the camera tracker
    turntable_model.py phase 1 (measure the base over a whole turn, fit the orbit)
    aruco_block_detector.py, advanced_aruco.py   ArUco detection of the base
    homography.py      the camera calibration (3x4 projection from hoop images)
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
    wire.py, puzzle_path.py  puzzle D's centreline and checkpoints
    selection.py, rrt.py, reachability.py, uncertainty.py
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
    lab_session.py     the whole lab session, recorded (guide: Prokop/docs/LAB_CHECK_GUIDE.md)
    lab_check.py       the single checks (dims, calibrate, timing, turntable, fov)
    measure_command_delay.py, log_motion.py, analyze_motion.py, camera_survey.py, analyze_survey.py
  tools/             offline generators: robot URDF, meshes, soft boxes, reachability map
  models/            URDFs and meshes (models/soft: the soft collision boxes)
  data/              calibrations, measured dimensions, the reachability map
  results/           what the scripts write (results/runs is not committed)
  tests/             pytest
```

## Running

From the repository root (the uv environment of the repo):

```bash
uv run final/run_solver.py                         # a whole attempt in the simulator (http://localhost:8080)
uv run final/run_solver.py --seed 3 --direction -1 # another placement / spin direction
uv run final/run_solver.py --stop-after 2          # perception + planning only
uv run final/run_solver.py --real --calibration final/data/calibration/<file>.json   # the robot
uv run final/lab/lab_session.py                    # the lab checks (see Prokop/docs/LAB_CHECK_GUIDE.md)
uv run final/simulation/viewer.py                  # the scene viewer
uv run pytest final/tests                          # the tests
```

On the real robot: home it by hand first; no script ever homes it.

## Conventions

- Packages import each other absolutely from `final/` (`from planning.wire import wire_path`);
  the scripts put `final/` on the import path themselves, so they run as plain files.
- Every file location comes from `common/paths.py`.
- The phases hand over dataclasses (`common/contracts.py`): `PerceptionResult` (1 -> 2),
  `PlanningResult` with its `Prediction` (2 -> 3).
- The history (experiments, the planner's development, measurements) is in `Prokop/docs/`.
