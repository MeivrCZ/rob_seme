"""Corrections fitted to the lab's checks, off unless asked for (shared by every phase).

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
    BASE_SHIFT    added to every perceived base position (robot frame, x, y): the
                  hoop sent over the base centre ended ~10 mm to the right in the
                  camera image (+y) and ~5 mm toward the robot (-x) of the real centre,
                  the same at every placement (Prokop, 2026-12-08: a consistent bias,
                  the gaps themselves too disturbed by the brake drop to fit); the
                  last base check (2026-12-05 18:03) agrees: real - perceived
                  (+5.3, -11.0), (+7.6, -10.2), (-5.0, -10.0) mm. The yaw is unchanged.

The flag must be seen before common.cell is imported (its constants are read at
import): the entry points call enable_from_argv() first.
"""
from __future__ import annotations

import os
import sys

ENV = "CRS97_FITTED"  # the environment variable that switches the corrections on
FLAG = "--fitted"  # the command-line flag that sets ENV
TABLE_RAISE = 0.0094  # m, the mean of the ten lab checks (see the module docstring)
BASE_SHIFT = (0.005, -0.010)  # m, robot frame (x, y), the observed bias (see the module docstring)


def enable_from_argv(argv: list[str] | None = None) -> None:
    """Turn the fitted corrections on if FLAG is among the command-line arguments.

    Args:
        argv: The arguments to look in; None means ``sys.argv``.
    """
    if FLAG in (sys.argv if argv is None else argv):
        os.environ[ENV] = "1"


def enabled() -> bool:
    """Return whether the fitted corrections are on (ENV is ``"1"``)."""
    return os.environ.get(ENV) == "1"


def base_shift() -> tuple[float, float]:
    """Return the shift [m] to add to a perceived base position.

    Returns:
        BASE_SHIFT (robot frame x, y) if the corrections are on, else (0, 0).
    """
    return BASE_SHIFT if enabled() else (0.0, 0.0)
