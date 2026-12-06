"""The simulator's ground truth and the diagnostics that judge a run against it.

Simulator only; nothing in the pipeline depends on this. Truth reads the scene through
the SimProcess (not the robot interface); run_solver.py creates it, and the phases call
the functions here only when a Truth is given: phase 1 compares its measurements and
its fitted model, phase 3 is probed while it runs (ExecutionProbe) and its traversal is
judged against the true, spinning puzzle (evaluate_traversal).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from common.attempt import FINAL_HEIGHT, TRACKER_LOST_AFTER
from common.cell import TABLE_Z
from common.contracts import OMEGA, BaseMeasurement, Plan, PuzzlePath, TurntableModel
from common.runlog import Log, PhaseFailed, deg, mm, wrap
from perception.turntable_orbit import MARKER_HEIGHT_ABOVE_TABLE_M
from common.hoop_pose import ring_in_flange
from planning.wire import SUCCESS_HEIGHT, ring_top_above_pad


class Truth:
    """What the simulator knows: the true placement, turntable angle and arm motion.

    Read through the SimProcess (the scene's ground truth, not the robot
    interface). Times are time.monotonic() like the pipeline's.

    Attributes:
        sim: The SimProcess.
        placement: The true placement (common.placement.Placement).
        direction: The spin direction (+1 CCW, -1 CW from above).
    """

    def __init__(self, sim, placement, direction: int) -> None:
        """Keep the simulator, its placement and the spin direction."""
        self.sim, self.placement, self.direction = sim, placement, direction

    def theta_at(self, t: float) -> float:
        """Return the true turntable angle [rad] at time t [s]."""
        return self.sim.truth_angle(t)

    def model(self) -> TurntableModel:
        """Return the true TurntableModel, anchored now (same chain as the contracts, tested equal)."""
        t = time.monotonic()
        p = self.placement
        return TurntableModel(axis_xy=np.asarray(p.turntable_xy, float),
                              base_offset=np.asarray(p.base_xy, float),
                              base_yaw=float(p.base_yaw), direction=self.direction,
                              omega=OMEGA, theta_ref=self.theta_at(t), t_ref=t)

    @property
    def track(self) -> list[tuple[float, np.ndarray]]:
        """The recorded true arm configurations: (time [s], q [rad]) pairs."""
        return self.sim.truth_track(0.0)

    def stop(self) -> None:
        """Do nothing (the simulator reads the truth on request); kept for the runner."""


# --- Phase 1 ---

def measurement_error(truth: Truth, m: BaseMeasurement, t_capture: float
                      ) -> tuple[float, float]:
    """Compare a base measurement with the truth at its capture time.

    Args:
        truth: The simulator's truth.
        m: The measurement.
        t_capture: Its capture time [s].

    Returns:
        ``(xy error [m], |yaw error| [rad])``.
    """
    xy_t, yaw_t = truth.model().measurement_at(t_capture)
    return np.linalg.norm(m.xy - xy_t), abs(wrap(m.yaw - yaw_t))


def compare_model_with_truth(model: TurntableModel, truth: Truth, log: Log,
                             record: dict) -> None:
    """Compare the fitted turntable model with the true one, now and 10 / 30 s ahead.

    Args:
        model: The fitted model.
        truth: The simulator's truth.
        log: The run's log.
        record: The phase's record (``model_error`` is written).

    Raises:
        PhaseFailed: The fitted spin direction is wrong.
    """
    true = truth.model()
    log(f"  truth: axis {np.round(true.axis_xy, 4)}, offset r = "
        f"{mm(np.linalg.norm(true.base_offset))}, direction {true.direction:+d}")
    t_now = time.monotonic()
    errors = {}
    for dt in (0.0, 10.0, 30.0):  # the prediction drifts with a wrong omega
        t = t_now + dt
        P, P_t = model.puzzle_T(model.theta_at(t)), true.puzzle_T(true.theta_at(t))
        dp = np.linalg.norm(P[:3, 3] - P_t[:3, 3])
        da = np.arccos(np.clip((np.trace(P[:3, :3].T @ P_t[:3, :3]) - 1) / 2, -1, 1))
        errors[f"+{dt:.0f}s"] = {"pos_mm": 1000 * dp, "rot_deg": float(np.rad2deg(da))}
        log(f"  puzzle pose error at now+{dt:.0f} s: {mm(dp)}, {np.rad2deg(da):.2f} deg")
    record["model_error"] = errors
    if model.direction != true.direction:
        raise PhaseFailed("fitted spin direction is wrong")


# --- Phase 3 ---

class ExecutionProbe:
    """Simulator-only diagnostics of phase 3 (observes, changes nothing).

    * every new estimate of the phase tracker against the true angle (the
      tracker's angle is in the fitted model's convention: compared by the base
      orientation, angle + base yaw);
    * every robot/camera call through the simulator link: when it was asked
      for and how long it took (the link serves one call at a time, so a robot
      command can wait behind a camera grab).

    Attributes:
        model: The fitted turntable model.
        truth: The simulator's truth.
        yaw_true: The true base yaw [rad].
        estimates: (wall time [s], estimate's t [s], error [rad]) per new estimate.
        calls: (call name, request time [s], done time [s]) per link call.
    """

    def __init__(self, robot, model: TurntableModel, truth: Truth) -> None:
        """Hook the simulator link to time every robot and camera call.

        Args:
            robot: The simulator's robot proxy (its ``_link``; without one nothing is timed).
            model: The fitted turntable model.
            truth: The simulator's truth.
        """
        self.model, self.truth = model, truth
        self.yaw_true = float(truth.placement.base_yaw)
        self.estimates: list[tuple[float, float, float]] = []  # (wall, est.t, error rad)
        self.calls: list[tuple[str, float, float]] = []  # (name, t_request, t_done)
        self._stop = threading.Event()
        self._tracker = None
        link = getattr(robot, "_link", None)
        if link is not None:
            inner = link.call

            def timed(kind, name, *args, **kwargs):
                """Make the link call and record its timing."""
                t0 = time.monotonic()
                try:
                    return inner(kind, name, *args, **kwargs)
                finally:
                    self.calls.append((name, t0, time.monotonic()))
            link.call = timed
            self._link, self._inner = link, inner

    def error(self, theta_fitted: float, t: float) -> float:
        """Return the fitted-convention angle minus the truth at t, by base orientation [rad].

        Args:
            theta_fitted: The angle in the fitted model's convention [rad].
            t: Its time [s].
        """
        return wrap(theta_fitted + self.model.base_yaw - self.truth.theta_at(t) - self.yaw_true)

    def watch(self, tracker) -> None:
        """Watch a phase tracker's estimates in a thread."""
        self._tracker = tracker
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        """Record every new estimate with its error against the truth (polled every 20 ms)."""
        last = None
        while not self._stop.wait(0.02):
            try:
                e = self._tracker.estimate()
            except RuntimeError:
                return
            if e.t != last:
                last = e.t
                self.estimates.append((time.monotonic(), e.t, self.error(e.theta, e.t)))

    def stop(self) -> None:
        """Stop watching and unhook the link."""
        self._stop.set()
        if getattr(self, "_link", None) is not None:
            self._link.call = self._inner

    def dump(self, robot, plan: Plan, result, executor, path: Path) -> None:
        """Save what an offline analysis needs, pickled (Prokop/experiments/execution_replay.py).

        Args:
            robot: The robot proxy (its camera_delay).
            plan: The plan executed.
            result: The executor's result, or None after an exception.
            executor: The executor (its start and timing).
            path: The pickle file to write.
        """
        import pickle
        from dataclasses import asdict
        t_now = time.monotonic()
        m, pl = self.model, self.truth.placement
        data = {
            "calls": self.calls, "estimates": self.estimates,
            "steps": [asdict(s) for s in (result.steps if result else [])],
            "reason": getattr(result, "reason", "") if result else "exception",
            "t_start": getattr(result, "t_start", None) if result else None,
            "t_attempt": executor.t_attempt,
            "track": self.truth.track,
            "grabs": self.truth.sim.truth_grabs(executor.t_attempt - 120.0),
            "truth_angle": (t_now, self.truth.theta_at(t_now)),
            "direction": self.truth.direction, "omega_true": OMEGA,
            "placement": {"turntable_xy": np.asarray(pl.turntable_xy, float),
                          "base_xy": np.asarray(pl.base_xy, float),
                          "base_yaw": float(pl.base_yaw)},
            "model": {"axis_xy": m.axis_xy, "base_offset": m.base_offset,
                      "base_yaw": m.base_yaw, "direction": m.direction, "omega": m.omega,
                      "theta_ref": m.theta_ref, "t_ref": m.t_ref},
            "plan": {"theta_start": plan.theta_start, "q_start": plan.q_start,
                     "steps": [(st.t_rel, np.asarray(st.q)) for st in plan.steps]},
            "camera_delay": float(robot.camera_delay),
            "command_delay": float(executor.timing.command_delay),
        }
        path.write_bytes(pickle.dumps(data))

    def report(self, robot, plan: Plan, result, log: Log, out: Path) -> None:
        """Log the diagnostics: the tracker, the link, the steps, an abort.

        Args:
            robot: The robot proxy.
            plan: The plan executed.
            result: The executor's result, or None.
            log: The run's log.
            out: The run folder (tracker.csv is written there).
        """
        log("\nDiagnostics (simulator truth):")
        self._report_tracker(log, out)
        self._report_link(log)
        self._report_steps(result, log)
        self._report_abort(robot, plan, result, log)

    def _report_tracker(self, log: Log, out: Path) -> None:
        """Report the tracker: each new estimate's error at its own time and the gaps between them."""
        if not self.estimates:
            return
        with (out / "tracker.csv").open("w") as f:
            f.write("wall_s,estimate_t_s,error_deg\n")
            for w, t, err in self.estimates:
                f.write(f"{w:.3f},{t:.3f},{np.rad2deg(err):.3f}\n")
        t0 = self.estimates[0][1]
        prev = None
        for w, t, err in self.estimates:
            gap = None if prev is None else t - prev
            if gap is None or gap > TRACKER_LOST_AFTER or abs(np.rad2deg(err)) > 1.0:
                log(f"  tracker estimate at t+{t - t0:6.2f} s: error {np.rad2deg(err):+6.2f} deg"
                    + ("" if gap is None else f" (after a gap of {gap:.2f} s)")
                    + f", available {w - t:.2f} s after its image")
            prev = t
        errs = np.rad2deg([e for _, _, e in self.estimates])
        log(f"  tracker: {len(errs)} estimates, error median {np.median(errs):+.2f} deg, "
            f"range {errs.min():+.2f} .. {errs.max():+.2f} deg (written to tracker.csv)")

    def _report_link(self, log: Log) -> None:
        """Report the link: how long the robot commands and camera grabs took."""
        moves = [(t0, t1) for name, t0, t1 in self.calls if name == "move_to_q"]
        grabs = [t1 - t0 for name, t0, t1 in self.calls if name == "grab_image"]
        if moves:
            waits = [t1 - t0 for t0, t1 in moves]
            log(f"  link: {len(moves)} move_to_q took {1000 * min(waits):.0f}..{1000 * max(waits):.0f} ms "
                f"(the simulated command itself blocks 25 ms); {len(grabs)} grab_image "
                f"{1000 * np.median(grabs):.0f} ms median")

    def _report_steps(self, result, log: Log) -> None:
        """Report the steps: the executor's correction vs what the truth needed."""
        track = self.truth.track
        for s in (result.steps if result else []):
            planned = s.theta_planned
            need_pred = wrap(self.truth.theta_at(s.t_arrival) + self.yaw_true
                             - self.model.base_yaw - planned)
            arrived = next((t for t, q in track if t >= s.t_send
                            and np.abs(np.asarray(q) - s.q).max() < np.deg2rad(0.3)), None)
            line = (f"  step {s.index}: correction {np.rad2deg(s.dtheta):+6.2f} deg; the truth "
                    f"needed {np.rad2deg(need_pred):+6.2f} deg at the predicted arrival")
            if arrived is not None:
                need_real = wrap(self.truth.theta_at(arrived) + self.yaw_true
                                 - self.model.base_yaw - planned)
                line += (f", {np.rad2deg(need_real):+6.2f} deg at the real one "
                         f"({arrived - s.t_arrival:+.2f} s late)")
            log(line)

    def _report_abort(self, robot, plan: Plan, result, log: Log) -> None:
        """Report an abort on a correction: which of its checks failed (recomputed from the reason)."""
        reason = getattr(result, "reason", "") if result else ""
        if not (reason.startswith("step ") and "correction of" in reason):
            return
        from execution.correction import (MAX_CORRECTION, MAX_JOINT_CHANGE, ik_numerical,
                                          rotation_about_axis)
        k = int(reason.split()[1].rstrip(":"))
        dtheta = np.deg2rad(float(reason.split("correction of")[1].split()[0]))
        q_plan = plan.steps[k].q
        T = rotation_about_axis(self.model.axis_xy, dtheta) @ robot.fk(q_plan)
        q, converged = ik_numerical(robot, T, q_plan)
        change = np.abs(q - q_plan)
        log(f"  abort at step {k} ({np.rad2deg(dtheta):+.1f} deg): |correction| <= "
            f"{np.rad2deg(MAX_CORRECTION):.0f} deg {abs(dtheta) <= MAX_CORRECTION}; IK converged "
            f"{converged}; within limits {bool(robot.in_limits(q))}; largest joint change "
            f"{np.rad2deg(change.max()):.1f} deg (joint {int(change.argmax()) + 1}, limit "
            f"{np.rad2deg(MAX_JOINT_CHANGE):.0f})")
        if self.estimates:
            w, t, err = self.estimates[-1]
            log(f"  the tracker's last estimate before the end: error {np.rad2deg(err):+.2f} deg")


def evaluate_traversal(robot, path: PuzzlePath, t_attempt: float, steps: list,
                       truth: Truth, log: Log, record: dict) -> None:
    """Judge the true hoop motion against the true, spinning puzzle (logged and recorded).

    Args:
        robot: The robot proxy (fk).
        path: The fine path along the wire.
        t_attempt: The start of the attempt [s]; earlier samples are left out.
        steps: The executor's step records.
        truth: The simulator's truth.
        log: The run's log.
        record: The phase's record.
    """
    true = truth.model()
    tool = ring_in_flange()
    samples = [(t, q) for t, q in truth.track if t >= t_attempt]
    if not samples:
        return
    dist = np.array([_distance_to_path(robot, tool, true, path.positions, t, q)
                     for t, q in samples])
    near = dist < 0.05  # while the ring is around the path at all
    if near.any():
        log(f"Truth: ring centre off the path while within 5 cm of it: max {mm(dist[near].max())}, "
            f"median {mm(np.median(dist[near]))} (the ring's inner radius is 30.0 mm)")
        record["ring_off_path_max_mm"] = 1000 * float(dist[near].max())
    else:
        log("Truth: the ring never came within 5 cm of the path")
    for s in steps:
        theta_true = true.theta_at(s.t_arrival)
        log(f"  step {s.index:2d}: planned theta {deg(s.theta_planned)}, predicted "
            f"{deg(s.theta_predicted)}, true {deg(theta_true)} (correction {deg(s.dtheta)})")
    _log_final_pose(robot, tool, true, samples[-1], log, record)


def _distance_to_path(robot, tool: np.ndarray, true: TurntableModel, points: np.ndarray,
                      t: float, q) -> float:
    """Return the ring centre's distance [m] from the path (checkpoint polyline, puzzle frame) at t.

    Args:
        robot: The robot proxy (fk).
        tool: The ring centre in the flange frame (4x4).
        true: The true turntable model.
        points: The path's points in the puzzle frame [m], shape (N, 3).
        t: The sample's time [s].
        q: The sample's configuration [rad].
    """
    ring = (robot.fk(q) @ tool)[:3, 3]
    P = true.puzzle_T(true.theta_at(t))
    local = (np.linalg.inv(P) @ np.append(ring, 1.0))[:3]
    a, b = points[:-1], points[1:]
    u = np.clip(np.einsum("ij,ij->i", local - a, b - a)
                / np.einsum("ij,ij->i", b - a, b - a), 0, 1)
    return np.linalg.norm(a + u[:, None] * (b - a) - local, axis=1).min()


def _log_final_pose(robot, tool: np.ndarray, true: TurntableModel, last, log: Log,
                    record: dict) -> None:
    """Log and record where the ring ended: its centre above the base top, its top above the pad.

    Args:
        robot: The robot proxy (fk).
        tool: The ring centre in the flange frame (4x4).
        true: The true turntable model.
        last: The last (time [s], q [rad]) sample.
        log: The run's log.
        record: The phase's record.
    """
    t_end, q_end = last
    ring = (robot.fk(q_end) @ tool)[:3, 3]
    height = ring[2] - (TABLE_Z + MARKER_HEIGHT_ABOVE_TABLE_M)  # base top = marker plane
    log(f"Truth: final ring centre {mm(height)} above the base top (success < {mm(FINAL_HEIGHT)})")
    record["final_height_mm"] = 1000 * float(height)
    top = ring_top_above_pad(np.linalg.inv(true.puzzle_T(true.theta_at(t_end)))
                             @ robot.fk(q_end) @ tool)
    log(f"Truth: whole ring's top {mm(top)} above the pad -> "
        f"{'SUCCESS' if top < SUCCESS_HEIGHT else 'NOT DONE'} (< {mm(SUCCESS_HEIGHT)})")
    record["ring_top_above_pad_mm"] = 1000 * float(top)
