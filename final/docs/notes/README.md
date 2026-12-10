# The team's working notes

Notes written during the development, kept here because the code's comments cite them
(measured values, experiments, the planner's history). They are as written at the time:
paths in them refer to the development layout of the repository, before the code was
gathered into `final/`:

| In the notes | Now |
|---|---|
| `Prokop/solver/…` | `common/`, `planning/`, `execution/` (by phase) |
| `Prokop/simulation.py`, `Prokop/collision.py`, `Prokop/cell.py` | `simulation/crs93_sim.py`, `simulation/collision.py`, `common/cell.py` |
| `Prokop/tools/…` (lab tools) | `lab/` |
| `Prokop/run_solver.py` | `run_solver.py` |
| `Prokop/experiments/lab/`, `Prokop/data/` | `results/lab/`, `data/` |
| `Prokop/experiments/motion_logs/` | `results/motion_logs/` |
| `Vojtěch/Homografy/…` | `perception/` |
| `Prokop/experiments/*.py` (one-off experiment scripts) | not included |

- `EXPERIMENTS.md`: the station measurements E1–E9 (October 2026).
- `MEASUREMENTS.md`: every measured value and its source.
- `PLANNER_EXPERIMENTS.md`: everything tried on the planner, and why.
- `SOFT_COLLISION.md`: the soft collision model and its validation.
- `LAB_CHECK_GUIDE.md`: the guide to the lab checks (`lab/lab_check.py`).
- `SOLVER_PLAN.md`: the original plan of the solver and its contracts.
