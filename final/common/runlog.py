"""A run's log and phases: the log file, the phase wrapper, number formatting."""

from __future__ import annotations

import contextlib
import time
import traceback
from pathlib import Path

import numpy as np


class PhaseFailed(RuntimeError):
    """A phase did not produce its output; the run stops."""


class Log:
    """Prints and writes to the run's log file."""

    def __init__(self, path: Path) -> None:
        """Opens the log file."""
        self.file = path.open("w", encoding="utf-8")

    def __call__(self, *parts) -> None:
        """Prints the parts and appends them to the log."""
        text = " ".join(str(p) for p in parts)
        print(text, flush=True)
        self.file.write(text + "\n")
        self.file.flush()


def mm(x) -> str:
    """x [m] as millimetres."""
    return f"{1000 * float(x):.1f} mm"


def deg(x) -> str:
    """x [rad] as signed degrees."""
    return f"{np.rad2deg(float(x)):+.2f} deg"


def wrap(a: float) -> float:
    """Angle a wrapped to (-pi, pi]."""
    return float(np.arctan2(np.sin(a), np.cos(a)))


@contextlib.contextmanager
def phase(log: Log, name: str, summary: dict):
    """Runs a phase: header, duration, and any exception turned into PhaseFailed."""
    log(f"\n=== {name} ===")
    t0 = time.monotonic()
    record = summary.setdefault("phases", {}).setdefault(name, {})
    try:
        yield record
        record["ok"] = True
    except PhaseFailed as error:
        record.update(ok=False, reason=str(error))
        log(f"--> FAILED: {error}")
        raise
    except Exception as error:  # a bug or an unexpected input in a module
        record.update(ok=False, reason=f"{type(error).__name__}: {error}")
        log(f"--> FAILED with an exception:\n{traceback.format_exc()}")
        raise PhaseFailed(record["reason"]) from error
    finally:
        record["seconds"] = round(time.monotonic() - t0, 2)
        log(f"({name}: {record['seconds']:.1f} s)")
