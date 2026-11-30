"""The whole lab check session (docs/LAB_CHECK_GUIDE.md) in one run, recorded.

Runs the checks of lab/lab_check.py in the guide's order, then the solver's dry
run (run_solver.py --real --stop-after 2) and the measurement of phase 3's time before
its wait (run_solver.py --real --stop-before-traversal, a few times: EXEC_OVERHEAD),
each as its own process with the
terminal attached, so every motion still asks the operator for Enter. Between the
checks it says what to set up, asks whether to run, skip or quit, collects what
only a person can give (the caliper values, what was seen by eye, notes), judges
each result against the guide's pass limits, and keeps a report up to date:

    final/results/lab/session_<time>/report.md     results, deviations, notes
    final/results/lab/session_<time>/session.json  everything, for --resume

The checks' own folders (log.txt, summary.json, images) stay where lab_check.py
and run_solver.py put them; the report links them. Nothing in the solver is
changed and nothing is committed.

Usage, from the repo root on the station PC:

    git pull && uv sync
    uv run final/lab/lab_session.py              # the whole session
    uv run final/lab/lab_session.py --resume     # go on with the latest session
    uv run final/lab/lab_session.py --only 4 5   # only some steps
    uv run final/lab/lab_session.py --sim        # the same against the simulator

Before the motion steps the robot must stand in q_home, homed BY HAND by Prokop
(the checks refuse otherwise; this script never homes). Keep a hand on the e-stop.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as a file: final/ on the import path (its packages)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths  # noqa: E402
from common.contracts import SPIN_PERIOD  # noqa: E402
REPO = paths.ROOT
LAB_CHECK = paths.ROOT / "lab" / "lab_check.py"
RUN_SOLVER = paths.ROOT / "run_solver.py"
LAB_OUT = paths.LAB_RESULTS
RUNS = paths.RUNS
CALIBRATION_DIR = paths.CALIBRATION_DIR
# The caliper values, kept across sessions: the dims step offers the last measured value
# (Enter keeps it, '-' clears it), so skipping an item or the step never erases one.
MEASURED_DIMS = paths.MEASURED_DIMS

DIMS_TOLERANCE_MM = 1.0
RUN_LIMIT_S = 120.0


@dataclass(frozen=True)
class Step:
    """A step of the session: the check, its title, whether it moves the robot, the set-up."""
    check: str
    title: str
    moves: bool
    setup: str


STEPS = {
    1: Step("dims", "the model's dimensions (caliper)", False,
            "No robot. Have a caliper and a tape ready: the puzzle, the hoop and the base."),
    2: Step("calibrate", "camera calibration (homography)", True,
            "THE ROBOT MOVES. Robot homed by hand, in q_home. Work area EMPTY: turntable, base "
            "and puzzle removed (the hoop goes down to 75 mm above the table). Someone at the "
            "e-stop."),
    3: Step("timing", "timing model on the real robot", True,
            "THE ROBOT MOVES (5 small moves near q_home, twice). Robot in q_home, the arm's "
            "surroundings free. Someone at the e-stop."),
    4: Step("turntable", "perception on the spinning turntable", False,
            "No motion. Put the turntable back, the base with the puzzle on it, spinning at the "
            "slowest speed, in the camera's view."),
    5: Step("fov", "where the camera sees the base", False,
            "No motion. Someone moves the base (turntable stopped, or by hand) along the edges "
            "and into the corners of the work area (x 0.337-0.637 m, y -0.2425..+0.2425 m). "
            "Ctrl+C ends the check."),
    6: Step("dryrun", "solver dry run (perception + planning, no motion)", False,
            "No motion. Set-up as in step 4 (turntable spinning, base and puzzle on it). The "
            "robot must stand in q_home."),
    7: Step("overhead", "phase 3's time before the wait (EXEC_OVERHEAD)", True,
            "THE ROBOT MOVES: the whole solver without the traversal, a few times: perception, "
            "planning, the approach to the waiting pose, the wait for the start angle, then back "
            "along the approach to q_home (it never enters the puzzle). Set-up as in step 4 "
            "(turntable spinning, base and puzzle on it), robot in q_home. Someone at the e-stop."),
}
MOTION_STEPS = {2, 3, 7}
OVERHEAD_RUNS = 3  # step 7's default number of runs


# --- terminal helpers ---

def ask(prompt: str, default: str = "") -> str:
    """Asks for a line; blank or end of input gives @default."""
    try:
        return input(prompt).strip() or default
    except EOFError:
        return default


def ask_float(prompt: str) -> float | None:
    """Asks for a number (a decimal comma is fine) until one is given; blank gives None."""
    while True:
        text = ask(prompt)
        if not text:
            return None
        try:
            return float(text.replace(",", "."))
        except ValueError:
            print("    a number in mm, or blank to skip")


def load_measured_dims() -> dict:
    """{what: {"mm": value, "date": ..., "session": ...}}, the last measured values."""
    try:
        return json.loads(MEASURED_DIMS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_measured_dims(values: dict, session: Path, cleared: set = frozenset()) -> None:
    """Stores the measured (not None) values over the earlier ones; removes the cleared."""
    data = load_measured_dims()
    for what in cleared:
        data.pop(what, None)
    for what, mm in values.items():
        if mm is not None:
            data[what] = {"mm": mm, "date": datetime.now().isoformat(timespec="seconds"),
                          "session": session.name}
    MEASURED_DIMS.parent.mkdir(parents=True, exist_ok=True)
    MEASURED_DIMS.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def banner(text: str) -> None:
    """Prints @text between two lines of '='."""
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78, flush=True)


# --- running the checks ---

def run_child(cmd: list[str]) -> tuple[int, str]:
    """Runs a child with the terminal (stdin/stdout) attached; stderr is shown live and
    kept (the checks report their refusals there). Ctrl+C goes to the child (fov ends
    that way); this script waits for it to finish."""
    print(f"$ {' '.join(cmd)}\n", flush=True)
    proc = subprocess.Popen(cmd, cwd=REPO, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace")
    err_lines: list[str] = []

    def pump():
        """Copies the child's stderr to ours, keeping the lines."""
        for line in proc.stderr:
            sys.stderr.write(line)
            sys.stderr.flush()
            err_lines.append(line)
    pump_thread = threading.Thread(target=pump, daemon=True)
    pump_thread.start()
    while True:
        try:
            code = proc.wait()
            break
        except KeyboardInterrupt:
            continue  # the child got the Ctrl+C too and ends on its own
    pump_thread.join(timeout=2.0)
    return code, "".join(err_lines)


def newest_folder(parent: Path, pattern: str, since: float) -> Path | None:
    """The newest folder in @parent matching @pattern made since @since (time.time)."""
    found = [p for p in parent.glob(pattern) if p.is_dir() and p.stat().st_mtime >= since - 1]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def read_summary(folder: Path | None) -> dict | None:
    """The folder's summary.json; None if there is none or it is broken."""
    if folder is None or not (folder / "summary.json").exists():
        return None
    try:
        return json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def error_tail(stderr: str, lines: int = 6) -> str:
    """The last @lines lines of a child's stderr."""
    return "\n".join(stderr.strip().splitlines()[-lines:])


@dataclass
class ChildRun:
    """A finished child: its exit code, stderr, output folder and summary.json."""
    code: int
    stderr: str
    folder: Path | None
    summary: dict | None

    def folder_str(self) -> str | None:
        """The output folder as a string (None if it made none)."""
        return str(self.folder) if self.folder else None


def run_and_collect(cmd: list[str], parent: Path, pattern: str, since: float) -> ChildRun:
    """Runs a child (run_child), then finds its newest output folder and reads its summary."""
    code, err = run_child(cmd)
    folder = newest_folder(parent, pattern, since)
    return ChildRun(code, err, folder, read_summary(folder))


# --- verdicts: (what, measured, limit, ok) rows ---

@dataclass
class VerdictRow:
    """A judged result: what, the measured value, the pass limit, ok (None: not judged)."""
    what: str
    measured: str
    limit: str
    ok: bool | None


def judge(rows: list[VerdictRow]) -> tuple[bool | None, list[dict]]:
    """The overall verdict (all judged rows ok; None if none judged) and the rows as dicts."""
    out = [asdict(r) for r in rows]
    judged = [r["ok"] for r in out if r["ok"] is not None]
    return (all(judged) if judged else None), out


def verdict_calibrate(s: dict) -> list[VerdictRow]:
    """Step 2: points recorded and the held-out errors of the calibration."""
    val = s.get("validation", {}) or {}
    px, mm = val.get("pixel_rmse"), val.get("xy_rmse_mm")
    return [VerdictRow("points recorded", f"{s.get('recorded')} of 27", ">= 15",
                       s.get("recorded", 0) >= 15),
            VerdictRow("held-out RMS [px]", fmt(px, 2), "< 3", None if px is None else px < 3),
            VerdictRow("held-out RMS in the table plane [mm]", fmt(mm, 2), "< 2",
                       None if mm is None else mm < 2),
            VerdictRow("RANSAC rejected", str((s.get("fit") or {}).get("rejected_ids")), "-", None)]


@dataclass
class TimingStats:
    """One run of the timing chain in ms: lateness per move, median, spread, move_to_q
    durations, the get_q period and the grab duration (None without the camera)."""
    err_ms: list
    median_ms: float
    spread_ms: float
    move_to_q_ms: list
    period_ms: float
    grab_ms: float | None


def timing_stats(rows: list[dict]) -> TimingStats:
    """The statistics of one run of the timing chain (lab_check's rows)."""
    moves = [r for r in rows if "move" in r]
    errs = [1000 * r["error_s"] for r in moves if r["error_s"] == r["error_s"]]
    mtq = [1000 * r["move_to_q_s"] for r in moves]
    grabs = [r for r in rows if "grabs" in r]
    errs_sorted = sorted(errs)
    return TimingStats(
        err_ms=errs, median_ms=errs_sorted[len(errs) // 2] if errs else float("nan"),
        spread_ms=(max(errs) - min(errs)) if errs else float("nan"),
        move_to_q_ms=mtq, period_ms=1000 * moves[0]["sample_period_s"] if moves else float("nan"),
        grab_ms=1000 * grabs[0]["grab_s_median"] if grabs else None)


def timing_run_rows(label: str, st: TimingStats) -> list[VerdictRow]:
    """The verdict rows of one run of the timing chain."""
    rows = [
        VerdictRow(f"{label}: lateness per move [ms]", ", ".join(f"{e:+.0f}" for e in st.err_ms),
                   "abs(median) <= 30", abs(st.median_ms) <= 30),
        VerdictRow(f"{label}: lateness median / spread [ms]",
                   f"{st.median_ms:+.0f} / {st.spread_ms:.0f}", "the same for all moves", None),
        VerdictRow(f"{label}: move_to_q [ms]", f"{min(st.move_to_q_ms):.0f}-{max(st.move_to_q_ms):.0f}",
                   "<= 60", max(st.move_to_q_ms) <= 60),
        VerdictRow(f"{label}: get_q period [ms]", f"{st.period_ms:.0f}", "40-80",
                   40 <= st.period_ms <= 80),
    ]
    if st.grab_ms is not None:
        rows.append(VerdictRow(f"{label}: grab duration [ms]", f"{st.grab_ms:.0f}", "note only", None))
    return rows


def verdict_timing(s: dict) -> list[VerdictRow]:
    """Step 3: each run's lateness, move_to_q and get_q period, and the camera's effect."""
    rows = []
    stats = {k: timing_stats(v) for k, v in s.items() if k in ("plain", "camera")}
    for key, label in (("plain", "run 1 (no camera)"), ("camera", "run 2 (camera grabbing)")):
        if key in stats:
            rows += timing_run_rows(label, stats[key])
    if "plain" in stats and "camera" in stats:
        p, c = stats["plain"], stats["camera"]
        d_late = c.median_ms - p.median_ms
        d_mtq = max(c.move_to_q_ms) - max(p.move_to_q_ms)
        rows.append(VerdictRow("run 2 - run 1: lateness / move_to_q [ms]",
                               f"{d_late:+.0f} / {d_mtq:+.0f}",
                               "within ~20", abs(d_late) <= 20 and abs(d_mtq) <= 20))
    return rows


def verdict_turntable(s: dict, track_s: float) -> list[VerdictRow]:
    """Step 4: detections, period, residuals and the tracker's drift against the fit."""
    d = s.get("tracker_minus_fit_deg") or []
    rate = abs(d[-1] - d[0]) / track_s if len(d) > 1 else None
    axis = s.get("axis_mm") or [float("nan")] * 2
    return [VerdictRow("detections", f"{s.get('detections')} of 10", ">= 8",
                       s.get("detections", 0) >= 8),
            VerdictRow("period [s]", fmt(s.get("period_s"), 2), "27.9-28.1",
                       27.9 <= s.get("period_s", 0) <= 28.1),
            VerdictRow("xy residual [mm]", fmt(s.get("xy_rmse_mm"), 2), "< 2",
                       s.get("xy_rmse_mm", 99) < 2),
            VerdictRow("yaw residual [deg]", fmt(s.get("yaw_rmse_deg"), 2), "< 1",
                       s.get("yaw_rmse_deg", 99) < 1),
            VerdictRow("tracker - fit drift [deg/s]", fmt(rate, 4), "< 0.03",
                       None if rate is None else rate < 0.03),
            VerdictRow("markers lost", str(s.get("lost")), "any", None),
            VerdictRow("axis [mm] / offset [mm] / direction",
                       f"({axis[0]:.1f}, {axis[1]:.1f}) / {fmt(s.get('offset_mm'), 1)} / "
                       f"{s.get('direction')}", "matches by eye", None)]


def verdict_fov(s: dict) -> list[VerdictRow]:
    """Step 5: how often markers were seen and where the base was seen (notes only)."""
    samples = s.get("samples") or []
    seen = [r for r in samples if r.get("markers", 0) > 0]
    both = [r for r in samples if r.get("markers", 0) >= 2]
    rows = [VerdictRow("images with markers", f"{len(seen)} of {len(samples)} ({len(both)} with both)",
                       "-", None)]
    pos = [r for r in seen if "x_mm" in r]
    if pos:
        xs, ys = [r["x_mm"] for r in pos], [r["y_mm"] for r in pos]
        rows.append(VerdictRow("base seen at x [mm]", f"{min(xs):.0f} to {max(xs):.0f}",
                               "work area 337-637", None))
        rows.append(VerdictRow("base seen at y [mm]", f"{min(ys):.0f} to {max(ys):.0f}",
                               "work area -242..+242", None))
    return rows


def predicted_end(log_text: str) -> float | None:
    """The 'predicted end' time [s] from the solver's log (the last one); None if none."""
    end = None
    for line in log_text.splitlines():
        if "predicted end" in line:
            try:
                end = float(line.split("predicted end")[1].split()[0])
            except (IndexError, ValueError):
                pass
    return end


def verdict_dryrun(s: dict, log_text: str) -> list[VerdictRow]:
    """Step 6: every phase ran, the key log lines, the predicted end within the limit."""
    phases = s.get("phases", {})
    rows = []
    for name, rec in phases.items():
        rows.append(VerdictRow(name, f"{'ok' if rec.get('ok') else 'FAILED: ' + str(rec.get('reason'))}, "
                                     f"{rec.get('seconds')} s", "ok", bool(rec.get("ok"))))
    rows.append(VerdictRow("result", str(s.get("result")), "all phases ran", None))
    for key in ("orbit", "margins from the uncertainties", "reachability map", "predicted end",
                "theta_start"):
        for line in log_text.splitlines():
            if key in line:
                rows.append(VerdictRow(key, line.strip(), "-", None))
                break
    end = predicted_end(log_text)
    if end is not None:
        rows.append(VerdictRow("predicted end [s]", f"{end:.1f}", f"< {RUN_LIMIT_S:.0f} minus the margin",
                               end < RUN_LIMIT_S))
    return rows


def fmt(x, digits: int) -> str:
    """@x with @digits decimals; '-' for None."""
    return "-" if x is None else f"{x:.{digits}f}"


# --- the session ---

class Session:
    """The session's record (session.json) and report (report.md) in its folder."""

    def __init__(self, folder: Path, args) -> None:
        """Loads the session in @folder, or starts a new one there."""
        self.folder = folder
        self.path = folder / "session.json"
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            folder.mkdir(parents=True, exist_ok=True)
            self.data = {"started": datetime.now().isoformat(timespec="seconds"),
                         "sim": args.sim, "host": platform.node(), "git": git_state(),
                         "calibration": None, "steps": {}, "notes": []}
        if args.calibration:
            self.data["calibration"] = str(args.calibration)
        self.save()

    def save(self) -> None:
        """Writes session.json and report.md."""
        self.path.write_text(json.dumps(self.data, indent=2, default=str), encoding="utf-8")
        (self.folder / "report.md").write_text(report(self.data), encoding="utf-8")

    def step(self, n: int) -> dict:
        """The record of step @n (created empty if new)."""
        return self.data["steps"].setdefault(str(n), {})


def git_state() -> dict:
    """The repo's HEAD, its subject and whether the working tree is modified."""
    def git(*a):
        """Runs git with @a in the repo; its stdout."""
        r = subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True)
        return r.stdout.strip()
    return {"head": git("rev-parse", "--short", "HEAD"), "subject": git("log", "-1", "--format=%s"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def start_as_predicted(delta_s: float) -> bool:
    """Whether the start (@delta_s against the prediction) is on time or whole turns early:
    the prediction keeps START_SLACK, so it may count a turn more than the robot needs;
    a late start means the start angle was missed."""
    turns = max(0, round(-delta_s / SPIN_PERIOD))
    return abs(delta_s + turns * SPIN_PERIOD) < 1.0


def overhead_run_rows(i: int, r: dict, assumed) -> list[VerdictRow]:
    """The verdict rows of step 7's run @i (phase 3's record @r)."""
    rows = [VerdictRow(f"run {i}: beyond the modelled approach [s]", f"{r['overhead_s']:.2f}",
                       f"<= EXEC_OVERHEAD {assumed:g}", r["overhead_s"] <= assumed)]
    if r.get("camera_ready_wait_s") is not None:
        rows.append(VerdictRow(f"run {i}: camera tracker, still waited for in phase 3 [s]",
                               f"{r['camera_ready_wait_s']:.2f}", "~0 (started after perception)", None))
    if r.get("approach_s") is not None:
        rows.append(VerdictRow(f"run {i}: approach real / model [s]",
                               f"{r['approach_s']:.2f} / {r['approach_model_s']:.2f}", "note only", None))
    if r.get("start_vs_prediction_s") is not None:
        rows.append(VerdictRow(f"run {i}: the start against the prediction [s]",
                               f"{r['start_vs_prediction_s']:+.1f}",
                               f"on time or whole turns early, within 1 (late = missed; a turn = "
                               f"{SPIN_PERIOD:g})", start_as_predicted(r["start_vs_prediction_s"])))
    return rows


def verdict_overhead(runs: list[dict]) -> list[VerdictRow]:
    """Step 7: phase 3's time before its wait beyond the modelled approach (EXEC_OVERHEAD)
    and the start against the prediction, per run and overall."""
    rows, overheads = [], []
    assumed = next((r["exec_overhead_assumed_s"] for r in runs if "exec_overhead_assumed_s" in r),
                   None)
    for i, r in enumerate(runs, 1):
        if "overhead_s" not in r:
            rows.append(VerdictRow(f"run {i}", f"no timing ({r.get('result', 'stopped early')})", "-", None))
            continue
        overheads.append(r["overhead_s"])
        rows += overhead_run_rows(i, r, assumed)
    if overheads:
        worst = max(overheads)
        rows.append(VerdictRow("worst beyond the modelled approach [s]", f"{worst:.2f}",
                               f"<= EXEC_OVERHEAD {assumed:g}", worst <= assumed))
        rows.append(VerdictRow("suggested EXEC_OVERHEAD [s] (worst + 0.5, to 0.5 s)",
                               f"{np.ceil(2 * (worst + 0.5)) / 2:.1f}", "run_solver.py", None))
    return rows


def lab_cmd(check: str, sim: bool, *extra: str) -> list[str]:
    """The command line of a lab_check.py check."""
    return [sys.executable, str(LAB_CHECK), check, *(["--sim"] if sim else []), *extra]


def solver_cmd(sim: bool, flags: list[str], extra: list[str]) -> list[str]:
    """The command line of run_solver.py: @flags, --real unless @sim, then @extra."""
    return [sys.executable, str(RUN_SOLVER), *flags, *([] if sim else ["--real"]), *extra]


def need_calibration(sess: Session) -> str | None:
    """The calibration file for steps 4-7: the session's, else (asked) the newest real one."""
    cal = sess.data.get("calibration")
    if cal and Path(cal).exists():
        return cal
    if sess.data["sim"]:
        return None  # the checks use the simulator's own calibration
    files = sorted((p for p in CALIBRATION_DIR.glob("homography_*.json") if "_sim" not in p.name),
                   key=lambda p: p.stat().st_mtime)
    if not files:
        print("No calibration: run step 2 first (or pass --calibration FILE).")
        return None
    answer = ask(f"No calibration from this session. Use the newest, {files[-1].name}? [Y/n] ", "y")
    if answer.lower().startswith("y"):
        sess.data["calibration"] = str(files[-1])
        return str(files[-1])
    return None


# --- the steps ---

def ask_dim(row: dict, old: float | None) -> tuple[float | None, bool]:
    """Asks for one measured dimension: (the value, whether it was cleared with '-')."""
    hint = f" [{old}]" if old is not None else ""
    while True:
        text = ask(f"  {row['what']} (model {row['model_mm']:.1f}){hint}: ")
        if text == "-":
            return None, True
        if not text:
            return old, False
        try:
            return float(text.replace(",", ".")), False
        except ValueError:
            print("    a number in mm, Enter to keep, '-' to clear")


def dim_row(row: dict, value: float | None) -> VerdictRow:
    """The verdict row of a measured dimension against the model (+-DIMS_TOLERANCE_MM)."""
    if value is None:
        return VerdictRow(row["what"], "-", f"{row['model_mm']:.1f} +-1", None)
    diff = value - row["model_mm"]
    return VerdictRow(row["what"], f"{value:.1f} ({diff:+.1f})", f"{row['model_mm']:.1f} +-1",
                      abs(diff) <= DIMS_TOLERANCE_MM)


def step_dims(rec: dict, sess: Session, t0: float) -> None:
    """Step 1: the model's dimensions, then the measured values asked and judged."""
    run = run_and_collect(lab_cmd("dims", False), LAB_OUT, "*_dims", t0)
    rec.update(exit=run.code, folder=run.folder_str(), stderr=error_tail(run.stderr))
    if run.summary is None:
        rec["verdict"] = None
        return
    print("\nEnter the measured values in mm. Enter = keep the value in [brackets] (the last "
          "measured one), '-' = clear it:")
    rows, measured = [], rec.setdefault("measured", {})
    last = load_measured_dims()
    cleared = set()
    for row in run.summary["rows"]:
        old = measured.get(row["what"])
        if old is None and row["what"] in last:
            old = last[row["what"]]["mm"]
        value, was_cleared = ask_dim(row, old)
        if was_cleared:
            cleared.add(row["what"])
        measured[row["what"]] = value
        rows.append(dim_row(row, value))
    rec["verdict"], rec["rows"] = judge(rows)
    save_measured_dims(measured, sess.folder, cleared)


def calibration_args(check: str, sess: Session, args, rec: dict) -> list[str] | None:
    """The extra command-line arguments of a step (calibration, tracker time); None if
    the step needs a calibration and has none (recorded as skipped)."""
    extra: list[str] = []
    if check in ("turntable", "fov", "dryrun", "overhead"):
        cal = need_calibration(sess)
        if cal is None and not sess.data["sim"] and check in ("turntable", "dryrun", "overhead"):
            rec.update(verdict=None, skipped="no calibration")
            return None
        if cal:
            extra += ["--calibration", cal]
    if check == "turntable":
        extra += ["--track", str(args.track)]
    return extra


def ask_overhead_runs() -> int:
    """How many runs step 7 makes (OVERHEAD_RUNS by default)."""
    n_runs = ask(f"How many runs? [{OVERHEAD_RUNS}] ", str(OVERHEAD_RUNS))
    return int(n_runs) if n_runs.strip().isdigit() else OVERHEAD_RUNS


def step_overhead(rec: dict, extra: list[str], sim: bool) -> None:
    """Step 7: run_solver --stop-before-traversal a few times (each confirmed on the robot)."""
    n_runs = ask_overhead_runs()
    runs, folders = [], []
    for i in range(n_runs):
        if not sim:
            go = ask(f"\n>>> Run {i + 1} of {n_runs}: the robot moves to the waiting pose and "
                     f"back (q_home first, someone at the e-stop).\n    Enter to start, "
                     f"anything else to stop: ")
            if go.strip():
                break
        t_run = time.time()
        run = run_and_collect(solver_cmd(sim, ["--stop-before-traversal"], extra), RUNS, "*", t_run)
        folders.append(run.folder_str())
        p3 = dict((run.summary or {}).get("phases", {}).get("Phase 3: execution", {}))
        p3["result"] = (run.summary or {}).get("result", f"exit {run.code}")
        runs.append(p3)
        if run.code:
            rec["stderr"] = error_tail(run.stderr)
    rec.update(exit=0, folder=folders[-1] if folders else None, runs=runs, folders=folders)
    rec["verdict"], rec["rows"] = judge(verdict_overhead(runs)) if runs else (None, [])


def step_dryrun(rec: dict, extra: list[str], sim: bool, t0: float) -> None:
    """Step 6: run_solver --stop-after 2 (perception and planning only), judged from its log."""
    run = run_and_collect(solver_cmd(sim, ["--stop-after", "2"], extra), RUNS, "*", t0)
    folder = run.folder
    log_text = (folder / "log.txt").read_text(encoding="utf-8", errors="replace") \
        if folder and (folder / "log.txt").exists() else ""
    rec.update(exit=run.code, folder=run.folder_str(), stderr=error_tail(run.stderr))
    rec["verdict"], rec["rows"] = judge(verdict_dryrun(run.summary, log_text)) if run.summary \
        else (False, [])


def step_check(check: str, rec: dict, sess: Session, args, extra: list[str], t0: float) -> None:
    """Steps 2-5: a lab_check.py check, judged; then the operator's questions."""
    sim = sess.data["sim"]
    run = run_and_collect(lab_cmd(check, sim, *extra), LAB_OUT,
                          f"*_{check}{'_sim' if sim else ''}", t0)
    s = run.summary
    rec.update(exit=run.code, folder=run.folder_str(), stderr=error_tail(run.stderr))
    if s is None:
        rec["verdict"] = False if run.code else None
        rec["rows"] = []
        print(f"\n(no summary: the check stopped. {error_tail(run.stderr, 2)})")
        return
    if check == "turntable":
        rows = verdict_turntable(s, args.track)
    else:
        rows = {"calibrate": verdict_calibrate, "timing": verdict_timing, "fov": verdict_fov}[check](s)
    rec["verdict"], rec["rows"] = judge(rows)
    if check == "calibrate" and s.get("path"):
        use = "y" if rec["verdict"] else ask(
            "The calibration did not pass. Use it for steps 4-6 anyway? [y/N] ", "n")
        if use.lower().startswith("y"):
            sess.data["calibration"] = s["path"]
    if check == "turntable":
        rec["by_eye"] = ask("Does the printed axis match where the turntable stands? "
                            "(y / n / what's off): ")
    if check == "fov":
        rec["edges"] = ask("Where did the markers stop being detected? (free text): ")


def do_step(n: int, sess: Session, args) -> None:
    """Runs step @n and records its result in the session."""
    step = STEPS[n]
    check = step.check
    rec = sess.step(n)
    rec.update(check=check, title=step.title, started=datetime.now().isoformat(timespec="seconds"))
    t0 = time.time()
    sim = sess.data["sim"]
    if check == "dims":
        step_dims(rec, sess, t0)
        return
    extra = calibration_args(check, sess, args, rec)
    if extra is None:
        return
    if check == "overhead":
        step_overhead(rec, extra, sim)
    elif check == "dryrun":
        step_dryrun(rec, extra, sim, t0)
    else:
        step_check(check, rec, sess, args, extra, t0)


def print_verdict(rec: dict) -> None:
    """Prints a step's rows and its overall verdict."""
    for r in rec.get("rows", []):
        mark = {True: "ok  ", False: "FAIL", None: "    "}[r["ok"]]
        print(f"  [{mark}] {r['what']}: {r['measured']}  (pass: {r['limit']})")
    v = rec.get("verdict")
    print(f"  -> {'PASS' if v else 'NOT PASSED' if v is False else 'no verdict'}"
          + (f" (exit code {rec.get('exit')})" if rec.get("exit") else ""))


# --- the report ---

DEVIATIONS_HELP = ("Constants by check (guide): dims -> `planning/wire.py` (`BAR_HALF`, `TOP_Z`, "
                   "`OPEN_END_X`, `ARC_RADIUS`, `JOG_*`, `RING_*`), marker height -> Vojtěch's "
                   "`MARKER_HEIGHT_ABOVE_TABLE_M`; timing offset -> `COMMAND_DELAY` in "
                   "`execution/timing.py`; period -> `SPIN_PERIOD` in `common/contracts.py`; residuals "
                   "and drift -> `planning/uncertainty.py`; phase 3's overhead -> `EXEC_OVERHEAD` in "
                   "`run_solver.py`.")


def report_header(data: dict) -> list[str]:
    """The report's title and the session's facts (host, git, calibration)."""
    return [f"# Lab check session {data['started']}" + (" (SIMULATOR)" if data["sim"] else ""), "",
            f"- host `{data['host']}`, git `{data['git']['head']}` ({data['git']['subject']})"
            + (", **working tree modified**" if data["git"]["dirty"] else ""),
            f"- calibration: `{data.get('calibration') or 'none yet'}`",
            "- guide: `Prokop/docs/LAB_CHECK_GUIDE.md`; the constants are NOT changed here", ""]


def step_result(rec: dict | None) -> str:
    """A step's result for the overview table."""
    if not rec:
        return "not run"
    if rec.get("skipped") and not rec.get("rows"):
        return f"skipped ({rec['skipped']})"
    v = rec.get("verdict")
    return "**pass**" if v else "**NOT PASSED**" if v is False else "no verdict"


def repo_relative(folder: str | None) -> str | None:
    """@folder relative to the repo (posix) when inside it, else as is."""
    return Path(folder).relative_to(REPO).as_posix() if folder and Path(folder).is_relative_to(REPO) \
        else folder


def report_overview(data: dict) -> list[str]:
    """The overview table: every step's result and folder."""
    lines = ["## Overview", "", "| # | Check | Result | Folder |", "|---|---|---|---|"]
    for n, step in STEPS.items():
        rec = data["steps"].get(str(n))
        rel = repo_relative((rec or {}).get("folder"))
        lines.append(f"| {n} | {step.check}: {step.title} | {step_result(rec)} | "
                     f"{f'`{rel}`' if rel else '-'} |")
    return lines


def report_step(n: int, step: Step, rec: dict | None) -> tuple[list[str], list[str]]:
    """A step's section of the report and its deviations (failed rows)."""
    lines, deviations = [], []
    if not rec or not rec.get("rows"):
        if rec and rec.get("stderr"):
            lines += ["", f"## {n}. {step.check}", "", "```", rec["stderr"], "```"]
        return lines, deviations
    lines += ["", f"## {n}. {step.check}: {step.title}", "", "| | Measured | Pass | |",
              "|---|---|---|---|"]
    for r in rec["rows"]:
        mark = {True: "ok", False: "**FAIL**", None: ""}[r["ok"]]
        lines.append(f"| {r['what']} | {r['measured']} | {r['limit']} | {mark} |")
        if r["ok"] is False:
            deviations.append(f"- step {n} ({step.check}): {r['what']}: {r['measured']} "
                              f"(pass: {r['limit']})")
    for key, label in (("by_eye", "Axis by eye"), ("edges", "Markers lost at"), ("note", "Note")):
        if rec.get(key):
            lines += ["", f"{label}: {rec[key]}"]
    if rec.get("stderr") and rec.get("exit"):
        lines += ["", "```", rec["stderr"], "```"]
    return lines, deviations


def report(data: dict) -> str:
    """The session's report.md: overview, each step's rows, the deviations, the notes."""
    lines = report_header(data) + report_overview(data)
    deviations = []
    for n, step in STEPS.items():
        step_lines, step_deviations = report_step(n, step, data["steps"].get(str(n)))
        lines += step_lines
        deviations += step_deviations
    lines += ["", "## Deviations for Prokop", "", DEVIATIONS_HELP, ""]
    lines += deviations or ["- none so far"]
    if data.get("notes"):
        lines += ["", "## Notes", ""] + [f"- {t}: {x}" for t, x in data["notes"]]
    return "\n".join(lines) + "\n"


# --- the session's loop ---

def session_folder(args) -> Path:
    """The folder of the session: the latest one with --resume (if any), else a new one."""
    folder = None
    if args.resume:
        old = sorted(LAB_OUT.glob("session_*" + ("_sim" if args.sim else "")))
        old = [p for p in old if args.sim or not p.name.endswith("_sim")]
        folder = old[-1] if old else None
        if folder is None:
            print("no session to resume: starting a new one")
    if folder is None:
        folder = LAB_OUT / f"session_{datetime.now():%Y%m%d_%H%M%S}{'_sim' if args.sim else ''}"
    return folder


def ask_choice(sess: Session) -> str:
    """Asks run / skip / note / quit; notes are recorded and the question repeated."""
    choice = ask("\nEnter = run, s = skip, n = add a note, q = quit: ").lower()
    while choice == "n":
        sess.data["notes"].append((datetime.now().strftime("%H:%M"), ask("  note: ")))
        sess.save()
        choice = ask("Enter = run, s = skip, n = add a note, q = quit: ").lower()
    return choice


def introduce_step(n: int, step: Step, sess: Session, args, warned_home: bool) -> bool:
    """Prints the step's banner, set-up, the homing warning (once) and an earlier result;
    returns whether the homing warning has been shown."""
    banner(f"Step {n}: {step.check} - {step.title}")
    print(step.setup)
    if step.moves and not args.sim and not warned_home:
        print("\n  The robot must be homed BY HAND by Prokop and stand in q_home (this "
              "script never homes;\n  the check refuses otherwise). Every motion asks for "
              "Enter: the OPERATOR presses it.")
        warned_home = True
    rec = sess.data["steps"].get(str(n))
    if rec and rec.get("verdict") is not None:
        print(f"\n  (already run in this session: {'pass' if rec['verdict'] else 'NOT PASSED'})")
    return warned_home


def run_step(n: int, sess: Session, args) -> None:
    """Runs step @n, saves, prints its verdict and asks for a note."""
    sess.step(n).pop("skipped", None)
    try:
        do_step(n, sess, args)
    finally:
        sess.save()
    rec = sess.step(n)
    print(f"\nStep {n} result:")
    print_verdict(rec)
    note = ask("Note for this step (blank = none): ")
    if note:
        rec["note"] = note
    sess.save()


def main() -> None:
    """Parses the command line and runs the session's steps one by one."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="every check against the simulator")
    ap.add_argument("--resume", action="store_true", help="continue the latest session")
    ap.add_argument("--only", type=int, nargs="+", choices=sorted(STEPS), help="run only these steps")
    ap.add_argument("--calibration", type=Path, help="an existing homography JSON for steps 4-6")
    ap.add_argument("--track", type=float, default=30.0, help="turntable: tracker seconds")
    args = ap.parse_args()

    LAB_OUT.mkdir(parents=True, exist_ok=True)
    folder = session_folder(args)
    sess = Session(folder, args)
    args.sim = sess.data["sim"]
    print(f"Lab check session{' (SIMULATOR)' if args.sim else ''}: {folder}\n"
          f"report: {folder / 'report.md'}")
    if sess.data["git"]["dirty"]:
        print("NOTE: the working tree has local changes (recorded in the report).")

    steps = args.only or sorted(STEPS)
    if args.sim and 1 in steps and not args.only:
        steps = [n for n in steps if n != 1]  # dims has nothing to simulate
    warned_home = False
    for n in steps:
        warned_home = introduce_step(n, STEPS[n], sess, args, warned_home)
        choice = ask_choice(sess)
        if choice == "q":
            break
        if choice == "s":
            if not sess.step(n).get("rows"):  # keep an earlier result (e.g. on --resume)
                sess.step(n).setdefault("skipped", "by the operator")
            sess.save()
            continue
        run_step(n, sess, args)

    sess.save()
    banner("Session recorded")
    print(f"{folder / 'report.md'}\n\nResume with: uv run final/lab/lab_session.py --resume"
          + (" --sim" if args.sim else "") + "\nNothing was committed: commit the results when "
          "Prokop asks (experiments/lab/, data/calibration/, runs/).")


if __name__ == "__main__":
    main()
