# Handoff for writing the technical report (CRS97 team, ROB1 2026)

For a Claude instance helping to write the technical report. Prokop wrote this with
Claude Code on 2026-12-06, from the repository, the docs and the lab sessions up to
2026-12-05. Read it first, then the files it points to.
**Ask Prokop** about everything marked ❓: those facts are not in the repo.

## 1. The assignment (in short)

The source is `courses_b3b33rob1_final_project [CourseWare Wiki].pdf` in the repo root, in Czech.

- **Task.** The robot holds a contrasting hoop and threads it over a puzzle (a bent
  bar) that stands on a base with ArUco markers. The base sits on a turntable
  spinning at its slowest speed.
- **Success.** At the end the hoop is threaded and less than 4 cm above the
  marker plate.
- **Limits.** At most 2 minutes per attempt and at most 3 failed attempts.
- **Unreachable placements.** The program must detect them and report them
  instead of moving.
- **Disqualification.** A collision of the robot with the table, the turntable or
  itself. Touching the puzzle after success is fine.
- **Our variant: D.** The trajectory needs the hoop to turn; 18 points, 6-DoF only.
  There are +2 bonus points if it works in both spin directions; our solver
  supports both (`--direction ±1`).
- **Required report chapters**, besides the description of the solution:
  - **Experiments:** what we did to verify the implementation. A map over the
    work area of where it works and where it doesn't is recommended.
  - **Contribution of the members:** every member needs a technical part.
    "Implementation vs. writing" is not acceptable, and each member must be able
    to explain their part.
  - **Use of AI:** 2–5 bullets on how AI was used and what helped most.
- **Deadlines.** Bonus for early submission: +2 until 8 Dec, +1 until 15 Dec.
  The regular deadline is 5 Jan 2027.

## 2. The station and the team

- **The station.**
  - Robot: CRS93, a 6-axis arm on the `ctu_crs` Python API (`fk`, `ik`,
    `move_to_q`, `get_q`, `grab_image`).
  - Camera: Basler ace 2, 1920×1200, about 1.17 m above the table, looking down.
    About 4.2 px/mm on the table.
  - Turntable: 28.0 s per turn.
  - Hoop: on a 3D-printed adapter screwed to the flange, held magnetically. The
    ring centre is 134.9 mm along the tool axis and 10 mm off it.
- **The team.** The repo directories are `Prokop/`, `Natka/`, `Vojtěch/`.
  - The final, tidied code is in `final/` (see `final/README.md`).
  - The original split is in `Prokop/docs/SOLVER_PLAN.md` §8:
    - **Vojtěch:** perception and estimation. ArUco detection of the base, the
      turntable fit, the camera phase tracker, the camera calibration
      (homography). Code: `final/perception/` (`aruco_block_detector.py`,
      `advanced_aruco.py`, `camera_phase_tracker.py`, `homography.py`).
    - **Natka:** planning. The puzzle path and checkpoints, hoop targets, the IK
      layer, safety metrics, roll/branch selection. Her code is in `Natka/`; parts
      were reused in `final/planning/` (`selection.py`, IK in `common/ik.py`).
      `PLANNER_EXPERIMENTS.md` §1–3 describes how her planner was tried and then
      replaced by the backward planner.
    - **Prokop:**
      - the simulator: `final/simulation/`, a drop-in for `ctu_crs` with the
        measured timing, a camera renderer and exact collisions;
      - the models (URDFs, the soft collision model);
      - the timing model, the executor and the corrections;
      - the approach, the backward planner, `run_solver.py` (the integration);
      - the lab tools (`final/lab/`) and the station measurements.
  - ❓ Confirm the final split with the team: who measured what at the lab, who
    did the calibration sessions, and what Natka and Vojtěch would describe as
    their part.

## 3. The solution (for the "solution" chapters)

`run_solver.py` runs one attempt in three phases. One deadline counts from the
program start (120 s).

1. **Perception** (`perception/turntable_model.py`).
   - The base is imaged over a whole turn (about 29 images). It is located by
     its two ArUco markers, mapped to the table through the camera calibration.
   - A circular orbit is fitted, giving the axis, the radius, the period, the
     direction and the phase.
   - A placement is unreachable if the markers are not seen.
   - The camera tracker (`camera_phase_tracker.py`) starts right after this
     phase and keeps estimating the turntable angle live.
2. **Planning** (`planning/plan_attempt.py`, `backward.py`, `spinning.py`).
   - **Path:** puzzle D's centreline gives checkpoints for the ring
     (`wire.py`, `puzzle_path.py`).
   - **Backward planner:** it plans from the end pose back in time, by binary
     subdivision along the wire. Each straight joint move is checked
     continuously against the turning puzzle at the predicted times (the
     robot's timing model).
   - **Collisions:** a **soft collision model** (boxes, separating-axis test,
     about 1.4 ms per query; `soft_collision.py`, `SOFT_COLLISION.md`) is used
     instead of the exact meshes.
   - **Margins:** derived from the measured uncertainties (`uncertainty.py`,
     k = 2): the hoop–puzzle margin is about 5–6 mm, and every configuration
     stays at least about 6° from the joint limits.
   - **Reachability map:** precomputed (`reachability.py`,
     `data/reachability_map.npz`). It rejects unreachable placements in about
     1 s and gives the start angles that can work.
   - **Search:** several end angles are planned in parallel. A plan is accepted
     if it ends within 120 s. The accepted plans are ordered robust first
     (`PLANNER_EXPERIMENTS.md` §9.14, "plan queue").
   - **Approach:** from `q_home` to the waiting pose, clear of the turning task
     (`approach.py`).
3. **Execution** (`execution/`).
   - The approach, then a wait for the planned turntable angle using the camera
     tracker. The tracker is frozen for the traversal, and a stale tracker waits
     one more turn.
   - The steps are sent just in time using the timing model: a 0.063 s
     effective command delay and trapezoidal, coordinated motion.
   - Each target is corrected for the measured phase error by numerical IK.

**Calibration** (`perception/homography.py`). The robot carries the hoop to a grid
of points at three heights, and the camera detects the ring.
- It fits a 3×4 DLT projection (Hartley normalisation, RANSAC, a held-out
  quarter for validation).
- Since 2026-12-05 it can also fit a physical camera model: OpenCV
  `calibrateCamera` with square pixels, the principal point fixed and radial k1.
- `model="auto"` keeps whichever is better on the held-out points.

**Simulator** (`final/simulation/`). `CRS93Sim` has the same API as `ctu_crs`, the
measured delays and motion profile, a rendered camera image and an exact collision
monitor. It runs as a separate process with a Viser 3D viewer. All the planning
development was done in it.

## 4. Automated tests (pytest)

There are about 156 tests in 22 files, in `final/tests/`; run them with
`uv run pytest final/tests`.

| File | Tests | What it tests |
|---|---|---|
| `test_simulation.py` | 27 | the simulator: motion profile, delays, queueing and blending, camera, API parity with `ctu_crs` |
| `test_wire_planner.py` | 16 | the puzzle centreline, checkpoints, the backward planner |
| `test_collision.py` | 11 | exact collision checks (arm, hoop, puzzle, table, cell) |
| `test_cell.py` | 9 | cell geometry (table height, cage, camera); the `--fitted` table |
| `test_timing.py` | 9 | the robot timing model against the simulator and the real logs |
| `test_camera.py` | 8 | the camera model and renderer |
| `test_contracts.py` | 8 | the data types handed between phases |
| `test_models.py` | 8 | the URDFs: FK against `ctu_crs`, the hoop chain |
| `test_placement.py` | 8 | random placements, the task scene |
| `test_collision_monitor.py` | 7 | the simulator's collision monitor (stops the robot on contact) |
| `test_soft_collision.py` | 7 | the soft model is a lower bound of the exact distance |
| `test_turntable_chain.py` | 5 | the turntable as a one-joint chain (FK equal to the reference to 1e-9) |
| `test_analyze.py`, `test_camera_survey.py` | 5 + 3 | the lab analysis tools |
| `test_viewer.py` | 5 | the 3D viewer |
| `test_executor.py` | 4 | executor: the hoop within 3 mm of its target on the spinning puzzle, both directions |
| `test_correction.py` | 3 | phase-error correction by IK |
| `test_rrt.py` | 3 | the RRT (static planner) |
| `test_sim_process.py` | 3 | the simulator in its own process |
| `test_homography_camera.py` | 3 | calibration: a synthetic distorted camera recovered (k1), round trip pixel ↔ table, save and load |
| `test_lab_offset.py` | 3 | the offset check's verdict on synthetic data |

Separate validation scripts:
- the soft collision model against the exact meshes over 500 random states: the
  soft model never overestimated the distance (`SOFT_COLLISION.md`, "Validation");
- the motion-log analysis (`Prokop/tools/analyze_motion.py --sim`).

## 5. Experiments (the core of the Experiments chapter)

The detail is in these docs, all written for the report:
- `Prokop/docs/EXPERIMENTS.md`: E1–E9, the station measurements;
- `Prokop/docs/PLANNER_EXPERIMENTS.md`: planning in the simulator and the
  first lab session;
- `Prokop/docs/MEASUREMENTS.md`: every value used, with its source, plus the
  superseded values;
- `Prokop/docs/SOFT_COLLISION.md`;
- `Prokop/docs/LAB_CHECK_GUIDE.md`: the lab check procedure.

### 5.1 Station measurements to build the simulator (2026-10-20/21; `EXPERIMENTS.md`)

- **E1, table height:** 25 mm below the top of the robot's foot.
- **E2, cell geometry:** work area 30 × 48.5 cm, cage, camera rail.
- **E3, turntable period:** 28.0 s per turn both ways, by stopwatch.
- **E4, homing and the hoop orientation.**
- **E5, motion profile and serial-line delays:**
  - coordinated trapezoidal motion;
  - motion starts 93–147 ms after `move_to_q`;
  - a `get_q` round trip takes 51 ms.
- **E6, queued moves:** they blend only when collinear in joint space.
- **E7, camera timing:** `grab_image` takes 186 ms.
- **E8, image delay and camera position:** a 108 ms image delay; the camera x
  was corrected by 3 cm.
- **E9, focal length estimate.**

### 5.2 Planning experiments in the simulator (`PLANNER_EXPERIMENTS.md`)

- **Static puzzle first** (§2–5), then the soft collision model, the waiting
  pose and the approach.
- **Spinning puzzle** (§9):
  - several planner designs were tried: a tier planner, RRT between checkpoints,
    a space-time tree. **Planning backwards in time** (§9.4) was the first
    success.
  - batches of 20 random placements (§9.7, §9.10):

    | Batch | Successes | All within 120 s? |
    |---|---|---|
    | 1 | 8 | no, 5 of them over 120 s |
    | 2 | 1 | |
    | 3 | 3 | |
    | 4 | 9 | yes |

  - in every batch, 9 of 20 placements were outside the camera's view.
    Unreachable placements were correctly refused.
  - path optimisation and task-space small moves were tried and dropped (§9.8,
    §9.9).
- **Reachability map** over the distance from the robot and the puzzle heading
  (§9.10): every checkpoint is reachable in 72 % of the cells, and nothing
  beyond 0.72 m from the robot axis. This is a candidate for the "map over the
  work area" the assignment recommends.

### 5.3 Lab session 1 (2026-11-27; §9.14)

- **Checks:**
  - the puzzle heights equal the CAD;
  - the hoop's outer diameter is 69.0 mm (CAD 69.6 mm);
  - the marker plane is 67.0 mm above the table (the model had 64.6 mm, so
    `BASE_FOAM` is now 27.4 mm);
  - calibration: 22/27 points, 1.24 mm (5.3 px) on held-out points;
  - moves arrived **57 ms early**, so `COMMAND_DELAY` went from 0.12 to 0.063 s.
- **Runs:** 20 traversals executed, all within 120 s (36–102 s).
  - **16 succeeded physically, 2 missed the threading, 2 touched the puzzle.**
  - 15 other runs stopped at perception (the base outside the camera view or too
    few detections); 4 had no plan.
- **Observed:**
  - the waiting hoop cleared the bar by about 1 mm;
  - the turntable jerks on part of its turn;
  - stale trackers gave phase errors of 4–7°.
- **Changes made after it:**
  - margins now include the calibration residual and the uneven turn;
  - a stale tracker waits one more turn;
  - the tracker starts right after perception;
  - `EXEC_OVERHEAD` 4 → 1 s;
  - the plan queue is ordered robust first.

### 5.4 Lab session 2 (2026-12-01; `final/results/lab/session_20261201_161741/report.md`)

- **Checks:**
  - calibration: 19 of 27 points, 1.15 mm held-out in the table plane, but
    5.08 px, which failed the < 3 px criterion;
  - timing: arrivals within −1 ms (no camera) and −10 ms (camera grabbing);
  - turntable perception: 10/10 detections, period 28.06 s, residuals 0.23 mm
    and 0.48°, tracker drift 0.026°/s;
  - dry run: predicted end 87.8 s;
  - `EXEC_OVERHEAD`: at most 0.05 s beyond the modelled approach.
- **Runs** (`final/results/runs/20261201_*`): 15 runs.
  - 3 dry runs stopped before the traversal;
  - 3 had no plan ending within 120 s;
  - 8 traversals were executed (5.9–10.2 s each).
  - Operator note: in the first run the hoop **touched the puzzle while
    waiting** for the phase, and in the second it blocked it.
  - ❓ Ask Prokop for the physical outcome of each executed run.
- **This led to the investigation below:** is the error at the waiting pose
  static geometry or dynamic perception?

### 5.5 Lab session 3: the hoop–puzzle offset investigation (2026-12-05)

New checks in `final/lab/lab_check.py`, measured by hand (caliper and ruler) and
compared with the model. Data: `final/results/lab/20261205_*`.

1. **`geometry`.** The turntable is stopped and the ring is placed around the
   puzzle's top bar at several angles. We measured the gaps (axial, above,
   below, robot side, far side) and compared them with the model.
   - Corrections before analysis: the hoop drops 8–10 mm before the brakes
     engage. One value (row B, "below") was uncorrected; Prokop fixed it from
     13.5 to 21.5.
   - Result: the task sits **5.6–7.4 mm higher** than modelled, plus a
     horizontal offset of about 12 mm (puzzle frame about (+12.5, +5.3) mm,
     with the old calibration).
2. **`calibrate` (new grid).**
   - The points are now placed by their image position over the whole image
     (4×4 per height, 3 heights).
   - Result: 48/48 points. The DLT is 1.96 px held-out, against 2.16 px for the
     physical model (k1 = −0.34), so the DLT is kept.
   - Coverage: x 0.40–0.60 m, y ±0.19 m (`data/calibration/homography_20261205_175242.json`).
3. **`hoop`.**
   - The ring is shown flat to the camera at 4 headings in 3 image spots, and the
     offset of the ring in the flange frame is fitted.
   - Result: camera, kinematics and hoop model **agree within about 1 mm**, and
     repeat to 0.2–1 mm. The hoop model is correct.
4. **`base`.**
   - The puzzle is removed, and the ring is lowered flat over the
     camera-measured base centre. We measured its gap to the four base edges
     (in the camera-image convention) and its height.
   - Height: the task is **10.3–13.3 mm higher** than modelled.
   - Horizontal: the base-frame offsets per round are (11.2, 0), (6.5, 10.4),
     (10.5, 7.2) mm. A fixed base-frame vector (+9.4, +5.9) mm fits with
     4.8 mm RMS.
   - The rounds cover only 34° of base yaw, so a world-frame cause cannot be
     told apart from a base-frame one.
5. **Ruler.**
   - The table is 26 mm below the foot top (the model assumed 25).
   - The base plus puzzle stack is about 3.3 mm taller than modelled.

**Outcome: the height fit.**
- One table offset makes all the height checks agree: **+9.4 mm**, with
  residuals within ±4 mm and 2.6 mm RMS.
- It is behind a flag: `--fitted` (`final/common/fitted.py`), used by
  `run_solver.py` and `lab_check.py`.
- With it, Prokop saw the solver's path look better and the waiting pose
  roughly centred.
- The horizontal offset (about 11–13 mm) is still open.

### 5.6 The offset check (added 2026-12-06, not yet run at the lab)

- **What it does.** `lab_check.py offset` repeats base-check rounds at several
  turntable angles. It then fits a constant world-frame vector, a constant
  base-frame vector, and both.
- **The verdict:** none / world / base / both / more data / not fittable. A fit
  counts if it leaves at most 2.5 mm RMS; it needs at least 4 rounds with no
  angle gap over 150°.
- **Testing so far:**
  - in the simulator it gives about 0 mm and the verdict "none";
  - on the three real rounds of 12-05 it gives "more data".
- **If the result is fittable,** the offset would go under `--fitted` like the
  table.
- ❓ Ask Prokop whether it was run and what it showed.

### 5.7 What to put in the report as "where it works"

- **Simulator.** The 20-seed batches (success, unreachable at perception,
  unreachable at planning) and the reachability map.
- **Lab.** About 16/20 physical successes on 11-27.
- **Limits:**
  - the camera's field of view: the markers must be visible, so placements near
    the work-area edges (|y| ≳ 0.2 m or x ≳ 0.6 m) are refused;
  - reach: nothing beyond 0.72 m;
  - the static offset found on 12-05.
- **Possible figure:** a map of the batch seeds' placements coloured by outcome.
  The placements come from `TaskScene.random_placement(default_rng(seed),
  WORK_AREA_XY)`, and the per-run `summary.json` files are in the simulator runs
  (not committed; they can be regenerated with `run_solver.py --seed N`).

## 6. Use of AI (material for the 2–5 bullets)

❓ Prokop should pick and phrase these. What this conversation shows:

- **Implementation with Claude Code:** the simulator, the backward planner, the
  soft collision model, the executor and timing model, and the integration in
  `run_solver.py`. The planner designs themselves (backward planning, the RRT
  between checkpoints, the space-time tree, the plan queue, the approach rings)
  were Prokop's ideas, marked "user design" in `PLANNER_EXPERIMENTS.md`.
- **Lab tooling:** `lab_check.py` / `lab_session.py` record every check with
  pass criteria. A second Claude instance ran at the station using
  `LAB_CHECK_GUIDE.md`, while the operator homed the robot by hand and confirmed
  every motion.
- **Analysis of measurements:** fitting the table height from three independent
  checks, finding convention mistakes (camera-view left/right, the axial face,
  the hoop drop before the brakes), and designing a check that can tell a world
  offset from a base offset.
- **Documentation:** the experiment logs in `Prokop/docs/` were written alongside
  the work, which is why they're report-ready.
- Probably the most useful: simulation-first development. Everything was tested
  against a simulator with the measured robot behaviour before using the scarce
  lab time.

## 7. Facts and conventions (to avoid mistakes in the text)

- **Frames:**
  - Robot base frame: x forward, y left, z up.
  - In the camera image the robot is at the top, +y is to the right and +x is
    down. So "left in the image" means −y, the robot's right.
- **Numbers:**
  - Table: TABLE_Z = +1.0 mm in the robot frame (+10.4 mm with `--fitted`).
  - The marker plane is 64.6 mm above the table in perception
    (`MARKER_HEIGHT_ABOVE_TABLE_M`).
  - The base plate is 125 mm square.
  - The ring hole radius is 30.0 mm (CAD) and the bar is 10 mm square, so there
    is about 20 mm of room around the bar.
- **Safety rules** used throughout: no script ever homes the robot; every motion
  waits for Enter.
- **Superseded values** (old table height, camera x, …) are listed in
  `MEASUREMENTS.md` if older logs disagree.
