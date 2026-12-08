# Lab check session 2026-12-05T14:37:01

- host `rob-crs93`, git `e8933b0` (Merge remote-tracking branch 'refs/remotes/origin/main' into prokop/planner)
- calibration: `none yet`
- guide: `Prokop/docs/LAB_CHECK_GUIDE.md`; the constants are NOT changed here

## Overview

| # | Check | Result | Folder |
|---|---|---|---|
| 1 | dims: the model's dimensions (caliper) | skipped (by the operator) | - |
| 2 | calibrate: camera calibration (homography) | skipped (by the operator) | - |
| 3 | timing: timing model on the real robot | skipped (by the operator) | - |
| 4 | turntable: perception on the spinning turntable | skipped (by the operator) | - |
| 5 | fov: where the camera sees the base | skipped (by the operator) | - |
| 6 | dryrun: solver dry run (perception + planning, no motion) | skipped (by the operator) | - |
| 7 | overhead: phase 3's time before the wait (EXEC_OVERHEAD) | skipped (by the operator) | - |

## Deviations for Prokop

Constants by check (guide): dims -> `planning/wire.py` (`BAR_HALF`, `TOP_Z`, `OPEN_END_X`, `ARC_RADIUS`, `JOG_*`, `RING_*`), marker height -> Vojtěch's `MARKER_HEIGHT_ABOVE_TABLE_M`; timing offset -> `COMMAND_DELAY` in `execution/timing.py`; period -> `SPIN_PERIOD` in `common/contracts.py`; residuals and drift -> `planning/uncertainty.py`; phase 3's overhead -> `EXEC_OVERHEAD` in `run_solver.py`.

- none so far
