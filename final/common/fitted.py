"""Corrections fitted to the lab's checks, off unless asked for.

They are not measurements of a part but offsets that make the model agree with what
the robot's own hoop measured against the task (lab/lab_check.py base, geometry,
2026-12-05). Off by default; on with `--fitted` on run_solver.py or lab/lab_check.py
(or CRS97_FITTED=1 in the environment, which the simulator's process inherits).

    TABLE_RAISE   the table (and everything on it) this much higher than the
                  foot-based TABLE_Z (common/cell.py): the base checks (ring -> base
                  plate top, 6 rounds, before the drop) put the task 10.3-13.3 mm
                  higher, the geometry check (ring -> top bar, 4 stops, drop corrected)
                  5.6-7.4 mm; the mean of the ten, 9.4 mm (residuals within +-4 mm,
                  2.6 mm RMS); it includes the turntable + foam stack measured 3.3 mm
                  taller than modelled. Camera calibrations keep their own table_z_m.

The flag must be seen before common.cell is imported (its constants are read at
import): the entry points call enable_from_argv() first.
"""
from __future__ import annotations

import os
import sys

ENV = "CRS97_FITTED"
FLAG = "--fitted"
TABLE_RAISE = 0.0094  # m


def enable_from_argv(argv: list[str] | None = None) -> None:
    """Turns the fitted corrections on if FLAG is among the command-line arguments."""
    if FLAG in (sys.argv if argv is None else argv):
        os.environ[ENV] = "1"


def enabled() -> bool:
    """Whether the fitted corrections are on."""
    return os.environ.get(ENV) == "1"
