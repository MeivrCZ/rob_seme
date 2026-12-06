"""Measure the robot's command delay and write it into the config (COMMAND_DELAY).

Lab tools (run at the station; built on lab/lab_check.py's timing chain).
COMMAND_DELAY is the time from a move_to_q call to the joints starting to move: the
executor's timing model (execution/timing.py) predicts every arrival from it, and the
simulator (simulation/crs93_sim.py) uses the same value. The lab check of 2026-11-27 found the
real robot about 57 ms ahead of the model with 0.12 s (lab/lab_check.py timing).

What it does (the same moves as `lab_check.py timing`: 5 small moves near q_home,
joints 1, 4 and 6 only, at speed 0.5, each sent 0.15 s before the previous one is
predicted to end, exactly as the executor sends a traversal):

1. measure: the chain with the current COMMAND_DELAY; the lateness of every move
   (median over its get_q samples of sample time - predicted time); the new delay is
   the current one plus the median lateness;
2. verify: the chain again with the new delay; it must come out within VERIFY_TOL;
3. write: COMMAND_DELAY in execution/timing.py and simulation/crs93_sim.py (the two must agree,
   tests/test_timing.py), rounded to 1 ms, only if the measurement is consistent (all
   moves within SPREAD_TOL of each other, the value within PLAUSIBLE) and the
   verification passed.

Every run (and every motion) asks for Enter first; the robot must stand in q_home,
homed by hand (this script never homes). Results: final/results/lab/
<time>_command_delay/ (log.txt, summary.json). Nothing is committed.

Usage:
    From the repo root on the station PC::

        uv run final/lab/measure_command_delay.py            # measure, verify, write
        uv run final/lab/measure_command_delay.py --dry-run  # measure and verify only
        uv run final/lab/measure_command_delay.py --sim [--port 8080]   # against the simulator (never writes)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as a file: final/ on the import path (its packages)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths  # noqa: E402
from lab import lab_check  # noqa: E402  (sets up the paths, the robot connection and the checks)

# The files that hold COMMAND_DELAY (they must agree, tests/test_timing.py).
CONFIG_FILES = (paths.ROOT / "execution" / "timing.py", paths.ROOT / "simulation" / "crs93_sim.py")
PATTERN = re.compile(r"^(COMMAND_DELAY = )([0-9.]+)(\s*#.*)$", re.M)  # the line to rewrite, comment kept
SPREAD_TOL = 0.015  # [s] the moves' lateness must agree to within this (a constant offset)
VERIFY_TOL = 0.010  # [s] |median lateness| allowed with the new delay
PLAUSIBLE = (0.02, 0.25)  # [s] a delay outside this is a measuring problem, not a delay


def current_delay() -> float:
    """Return the COMMAND_DELAY now in the config (execution/timing.py) [s]."""
    from execution.timing import COMMAND_DELAY
    return float(COMMAND_DELAY)


def write_delay(value: float, log) -> None:
    """Write COMMAND_DELAY = @value into every config file.

    Args:
        value: The new delay [s] (written with 3 decimals).
        log: The run's log (lab_check.Log).

    Raises:
        SystemExit: A file has no COMMAND_DELAY line (the files before it are written).
    """
    for path in CONFIG_FILES:
        text = path.read_text(encoding="utf-8")
        new, n = PATTERN.subn(lambda m: f"{m.group(1)}{value:.3f}{m.group(3)}", text, count=1)
        if n != 1:
            raise SystemExit(f"COMMAND_DELAY not found in {path}: nothing written")
        path.write_text(new, encoding="utf-8")
        log(f"  written: {path.relative_to(paths.ROOT)}: COMMAND_DELAY = {value:.3f}")


def measure(robot, delay: float, label: str, args, log) -> dict:
    """Run the timing chain once (no camera thread) with @delay and measure its lateness.

    Args:
        robot: The robot (in q_home).
        delay: The COMMAND_DELAY to predict with [s].
        label: The run's name (for the operator and the log).
        args: The parsed command line (``sim``).
        log: The run's log.

    Returns:
        {"delay", "late_s" (per move), "median_s", "spread_s" (finite moves only),
        "moves" (lab_check's rows)} [s].
    """
    from execution.timing import RobotTiming
    timing = RobotTiming(robot, lab_check.TIMING_SPEED, command_delay=delay)
    lab_check.confirm(args, f"{label}: {len(lab_check.TIMING_CHAIN)} small moves near q_home "
                            f"at speed {lab_check.TIMING_SPEED} (COMMAND_DELAY {delay:.3f} s), "
                            f"back to q_home.")
    robot.set_speed_relative(lab_check.TIMING_SPEED)
    rows = [r for r in lab_check.run_chain(robot, timing, False, log) if "move" in r]
    late = np.array([r["error_s"] for r in rows])
    log(f"\n{label} (COMMAND_DELAY {delay:.3f} s): lateness per move "
        + ", ".join(f"{1000 * x:+.0f}" for x in late) + " ms")
    good = late[np.isfinite(late)]
    return {"delay": delay, "late_s": late.tolist(),
            "median_s": float(np.median(good)) if len(good) else float("nan"),
            "spread_s": float(np.ptp(good)) if len(good) else float("nan"), "moves": rows}


def check_chain_free(robot, log) -> None:
    """Check the timing chain against the table and the cell in the soft model.

    Args:
        robot: The robot.
        log: The run's log.

    Raises:
        SystemExit: The chain collides.
    """
    from execution.timing import RobotTiming
    chain = [robot.q_home] + lab_check.timing_targets(robot)
    ok, least = lab_check.path_free(lab_check.free_scene(),
                                    RobotTiming(robot, lab_check.TIMING_SPEED), chain)
    log(f"the chain is {'free' if ok else 'NOT free'} of the table and the cell "
        f"({1000 * least:.0f} mm)")
    if not ok:
        raise SystemExit("the chain collides in the soft model: not moving")


def measurement_problems(first: dict, new: float) -> list[str]:
    """List why the measurement cannot be trusted (empty if it can).

    No lateness, the moves disagree by more than SPREAD_TOL, or the new delay is
    outside PLAUSIBLE.

    Args:
        first: measure()'s result.
        new: The new delay [s].
    """
    problems = []
    if not np.isfinite(first["median_s"]):
        problems.append("no lateness measured")
    if first["spread_s"] > SPREAD_TOL:
        problems.append(f"the moves disagree by {1000 * first['spread_s']:.0f} ms "
                        f"(> {1000 * SPREAD_TOL:.0f}): not a constant delay")
    if not PLAUSIBLE[0] <= new <= PLAUSIBLE[1]:
        problems.append(f"{new:.3f} s is outside {PLAUSIBLE} s")
    return problems


def verify(robot, new: float, args, log, summary: dict, problems: list[str]) -> None:
    """Step 2: run the chain again with the new delay; a miss is added to @problems.

    Args:
        robot: The robot.
        new: The new delay [s].
        args: The parsed command line.
        log: The run's log.
        summary: The run's summary (its "verify" is set).
        problems: The problems found so far (appended to).
    """
    second = measure(robot, new, "2. verify", args, log)
    summary["verify"] = second
    log(f"  median {1000 * second['median_s']:+.0f} ms with the new delay "
        f"(must be within +-{1000 * VERIFY_TOL:.0f} ms)")
    if not abs(second["median_s"]) <= VERIFY_TOL:
        problems.append(f"the verification is off by {1000 * second['median_s']:+.0f} ms")


def conclude(old: float, new: float, problems: list[str], args, log, summary: dict) -> None:
    """Step 3: write the new delay, unless there are problems, it is the simulator or a
    dry run, or nothing changes.

    Args:
        old: The current delay [s].
        new: The measured delay [s].
        problems: Why the measurement cannot be trusted.
        args: The parsed command line (``sim``, ``dry_run``).
        log: The run's log.
        summary: The run's summary ("written" set when written).
    """
    if problems:
        log("\nNOT written: " + "; ".join(problems))
    elif args.sim or args.dry_run:
        log(f"\nnot written ({'simulator' if args.sim else '--dry-run'}): COMMAND_DELAY would "
            f"be {new:.3f} s")
    elif abs(new - old) < 0.001:
        log(f"\nCOMMAND_DELAY {old:.3f} s confirmed: nothing to change")
    else:
        log("\n3. write")
        write_delay(new, log)
        summary["written"] = True
        log("\nCommit it when Prokop says so:\n  git add final/execution/timing.py "
            "final/simulation/crs93_sim.py && git commit -m \"COMMAND_DELAY measured\" && git push")


def main() -> None:
    """Measure, verify and (if all is consistent) write COMMAND_DELAY."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="against the simulator (never writes)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--dry-run", action="store_true", help="measure and verify, don't write")
    args = ap.parse_args()
    folder = lab_check.OUT / f"{datetime.now():%Y%m%d_%H%M%S}_command_delay{'_sim' if args.sim else ''}"
    log = lab_check.Log(folder)
    log(f"command delay ({'simulator' if args.sim else 'REAL ROBOT'}); results in {folder}")
    old = current_delay()
    summary: dict = {"old": old}
    with lab_check.connected(args, log) as (robot, _sim):
        try:  # the summary is written whatever happens (before the simulator stops)
            check_chain_free(robot, log)
            first = measure(robot, old, "1. measure", args, log)
            summary["measure"] = first
            new = round(old + first["median_s"], 3)
            log(f"  median {1000 * first['median_s']:+.0f} ms, spread {1000 * first['spread_s']:.0f} ms"
                f" -> COMMAND_DELAY {old:.3f} -> {new:.3f} s")
            problems = measurement_problems(first, new)
            if not problems:
                verify(robot, new, args, log, summary, problems)
            summary.update(new=new, problems=problems)
            conclude(old, new, problems, args, log, summary)
        finally:
            (folder / "summary.json").write_text(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
