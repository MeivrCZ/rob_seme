# Lab check session 2026-12-01T16:17:41

- host `rob-crs93`, git `3f7cb7e` (final: the whole repo tidied, by phase)
- calibration: `/home/dvorapro/Desktop/semestralka/rob_seme/final/data/calibration/homography_20261201_162325.json`
- guide: `Prokop/docs/LAB_CHECK_GUIDE.md`; the constants are NOT changed here

## Overview

| # | Check | Result | Folder |
|---|---|---|---|
| 1 | dims: the model's dimensions (caliper) | skipped (by the operator) | - |
| 2 | calibrate: camera calibration (homography) | **NOT PASSED** | `results/lab/20261201_162114_calibrate` |
| 3 | timing: timing model on the real robot | **pass** | `results/lab/20261201_162338_timing` |
| 4 | turntable: perception on the spinning turntable | **pass** | `results/lab/20261201_162712_turntable` |
| 5 | fov: where the camera sees the base | skipped (by the operator) | - |
| 6 | dryrun: solver dry run (perception + planning, no motion) | **pass** | `results/runs/20261201_162814` |
| 7 | overhead: phase 3's time before the wait (EXEC_OVERHEAD) | **pass** | `results/runs/20261201_163226` |

## 2. calibrate: camera calibration (homography)

| | Measured | Pass | |
|---|---|---|---|
| points recorded | 19 of 27 | >= 15 | ok |
| held-out RMS [px] | 5.08 | < 3 | **FAIL** |
| held-out RMS in the table plane [mm] | 1.15 | < 2 | ok |
| RANSAC rejected | [] | - |  |

## 3. timing: timing model on the real robot

| | Measured | Pass | |
|---|---|---|---|
| run 1 (no camera): lateness per move [ms] | +3, +1, -1, -2, -3 | abs(median) <= 30 | ok |
| run 1 (no camera): lateness median / spread [ms] | -1 / 6 | the same for all moves |  |
| run 1 (no camera): move_to_q [ms] | 0-11 | <= 60 | ok |
| run 1 (no camera): get_q period [ms] | 51 | 40-80 | ok |
| run 2 (camera grabbing): lateness per move [ms] | -8, -9, -10, -12, -13 | abs(median) <= 30 | ok |
| run 2 (camera grabbing): lateness median / spread [ms] | -10 / 6 | the same for all moves |  |
| run 2 (camera grabbing): move_to_q [ms] | 0-0 | <= 60 | ok |
| run 2 (camera grabbing): get_q period [ms] | 52 | 40-80 | ok |
| run 2 (camera grabbing): grab duration [ms] | 184 | note only |  |
| run 2 - run 1: lateness / move_to_q [ms] | -10 / -10 | within ~20 | ok |

## 4. turntable: perception on the spinning turntable

| | Measured | Pass | |
|---|---|---|---|
| detections | 10 of 10 | >= 8 | ok |
| period [s] | 28.06 | 27.9-28.1 | ok |
| xy residual [mm] | 0.23 | < 2 | ok |
| yaw residual [deg] | 0.48 | < 1 | ok |
| tracker - fit drift [deg/s] | 0.0257 | < 0.03 | ok |
| markers lost | 0 | any |  |
| axis [mm] / offset [mm] / direction | (510.6, -92.6) / 27.3 / -1 | matches by eye |  |

## 6. dryrun: solver dry run (perception + planning, no motion)

| | Measured | Pass | |
|---|---|---|---|
| Phase 1: turntable model | ok, 29.2 s | ok | ok |
| Phase 2: plan | ok, 12.58 s | ok | ok |
| result | all phases ran | all phases ran |  |
| orbit | P1.3: fit_orbit | - |  |
| margins from the uncertainties | P2: margins from the uncertainties: hoop-puzzle 5.6 mm, joint limits 6.9 deg (k = 2: angle sd 1.22 deg incl. speed sd 0.049 deg/s over 12 s and uneven turn 0.71 deg, position sd 0.41 mm, calibration 1.15 mm, reach 115 mm, dimensions sd 0.58 mm) | - |  |
| reachability map | P2: reachability map (36 ms): checkpoints reachable in 74, 80, 100, 100, 100, 100, 100 % of the turntable's angles; start angles from which all are reachable in time: 70 % | - |  |
| predicted end | predicted end 87.8 s after the start (limit 120 s) | - |  |
| predicted end [s] | 87.8 | < 120 minus the margin | ok |

## 7. overhead: phase 3's time before the wait (EXEC_OVERHEAD)

| | Measured | Pass | |
|---|---|---|---|
| run 1: beyond the modelled approach [s] | 0.05 | <= EXEC_OVERHEAD 1 | ok |
| run 1: camera tracker, still waited for in phase 3 [s] | 0.00 | ~0 (started after perception) |  |
| run 1: approach real / model [s] | 4.46 / 4.51 | note only |  |
| run 1: the start against the prediction [s] | +0.3 | on time or whole turns early, within 1 (late = missed; a turn = 28) | ok |
| run 2: beyond the modelled approach [s] | 0.03 | <= EXEC_OVERHEAD 1 | ok |
| run 2: camera tracker, still waited for in phase 3 [s] | 0.00 | ~0 (started after perception) |  |
| run 2: approach real / model [s] | 4.56 / 4.62 | note only |  |
| run 2: the start against the prediction [s] | +0.3 | on time or whole turns early, within 1 (late = missed; a turn = 28) | ok |
| run 3: beyond the modelled approach [s] | 0.01 | <= EXEC_OVERHEAD 1 | ok |
| run 3: camera tracker, still waited for in phase 3 [s] | 0.00 | ~0 (started after perception) |  |
| run 3: approach real / model [s] | 7.61 / 7.69 | note only |  |
| run 3: the start against the prediction [s] | -28.1 | on time or whole turns early, within 1 (late = missed; a turn = 28) | ok |
| worst beyond the modelled approach [s] | 0.05 | <= EXEC_OVERHEAD 1 | ok |
| suggested EXEC_OVERHEAD [s] (worst + 0.5, to 0.5 s) | 1.0 | run_solver.py |  |

Note: first one touched puzzle on waiting for the phase to align, second straight up blocked it

## Deviations for Prokop

Constants by check (guide): dims -> `planning/wire.py` (`BAR_HALF`, `TOP_Z`, `OPEN_END_X`, `ARC_RADIUS`, `JOG_*`, `RING_*`), marker height -> Vojtěch's `MARKER_HEIGHT_ABOVE_TABLE_M`; timing offset -> `COMMAND_DELAY` in `execution/timing.py`; period -> `SPIN_PERIOD` in `common/contracts.py`; residuals and drift -> `planning/uncertainty.py`; phase 3's overhead -> `EXEC_OVERHEAD` in `run_solver.py`.

- step 2 (calibrate): held-out RMS [px]: 5.08 (pass: < 3)
