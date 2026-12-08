"""A run's log and phases: the log file, the phase wrapper, number formatting.

Used by run_solver.py and every phase: ``phase`` wraps a phase so that any failure
is logged, recorded in the run summary and turned into PhaseFailed, which stops the run.
"""

from __future__ import annotations

import contextlib
import time
import traceback
from pathlib import Path

import numpy as np


class PhaseFailed(RuntimeError):
    """A phase did not produce its output; the run stops."""


class Log:
    """Print and write to the run's log file.

    ``log(...)`` is the brief output, always printed; ``log.detail(...)`` is printed
    only when verbose. Both always go to the log file.

    Attributes:
        file: The open log file (text, UTF-8).
        verbose: Whether the details are printed too.
    """

    def __init__(self, path: Path, verbose: bool = False) -> None:
        """Open (truncate) the log file at ``path``."""
        self.file = path.open("w", encoding="utf-8")
        self.verbose = verbose

    def __call__(self, *parts) -> None:
        """Print the parts, joined by spaces, and append them to the log."""
        self._write(" ".join(str(p) for p in parts), True)

    def detail(self, *parts) -> None:
        """Append the parts to the log; print them only when verbose."""
        self._write(" ".join(str(p) for p in parts), self.verbose)

    def _write(self, text: str, show: bool) -> None:
        if show:
            print(text, flush=True)
        self.file.write(text + "\n")
        self.file.flush()


def mm(x) -> str:
    """Format a length x [m] as millimetres."""
    return f"{1000 * float(x):.1f} mm"


def deg(x) -> str:
    """Format an angle x [rad] as signed degrees."""
    return f"{np.rad2deg(float(x)):+.2f} deg"


def wrap(a: float) -> float:
    """Return the angle a [rad] wrapped to (-pi, pi]."""
    return float(np.arctan2(np.sin(a), np.cos(a)))


@contextlib.contextmanager
def phase(log: Log, name: str, summary: dict):
    """Run a phase: header, duration, and any exception turned into PhaseFailed.

    Args:
        log: The run's log.
        name: The phase's name (the header and the key in the summary).
        summary: The run summary; the phase's record goes to ``summary["phases"][name]``.

    Yields:
        The phase's record (a dict the phase may add its results to); ``ok``,
        ``reason`` and ``seconds`` are filled in here.

    Raises:
        PhaseFailed: The phase raised anything (the original exception is chained).
    """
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
