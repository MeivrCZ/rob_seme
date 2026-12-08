"""Phase 2: the plan for the attempt (the backward planner, the plan queue, the approach).

Called by run_solver.py after phase 1 (perception). First the margins follow from the
run's uncertainties (planning.uncertainty) and the reachability map screens the
placement. Then the wire is planned backwards in time from several end angles in
parallel (planning.spinning.plan_spinning); a plan counts only if it is predicted to
end within the attempt's limit (RUN_LIMIT from the program start); the plans found are
put in a priority queue (plan_queue: robust before fast) and the first is taken, with
its approach from q_home clear of the swept volume. The chosen plan and its predicted
timing go to the run's record and to phase 3 (execution).
"""

from __future__ import annotations

import functools
import time
from dataclasses import dataclass, replace

import numpy as np

from common.attempt import (APPROACH_MIN, EXEC_OVERHEAD, QUEUE_LIMIT_NEAR, QUEUE_SINGULAR_NEAR,
                            RUN_LIMIT, START_SLACK, TIME_MARGIN, TRAVERSAL_MIN)
from common.contracts import PerceptionResult, PlanningResult, Prediction, TurntableModel
from common.runlog import Log, PhaseFailed, deg, mm
from execution.timing import RobotTiming
from common.hoop_pose import FACE_NAMES
from planning import spinning
from planning.spinning import plan_spinning
from planning.moves import WAIT_MARGIN, wait_gap
from planning.reachability import MAP_PATH, ReachabilityMap
from planning.soft_collision import SoftScene
from planning.uncertainty import Margins
from planning.wire import wire_path


@dataclass
class AttemptClock:
    """What decides whether a plan ends in time.

    Attributes:
        timing: The robot's timing model.
        model: The perceived turntable model.
        t_base: The program's start [s, time.monotonic()].
        log: The run's log.
    """

    timing: RobotTiming
    model: TurntableModel
    t_base: float
    log: Log

    @property
    def t_limit(self) -> float:
        """The attempt's end: the program start + RUN_LIMIT [s, time.monotonic()]."""
        return self.t_base + RUN_LIMIT


def predicted_end(timing, model: TurntableModel, theta_start: float, result,
                  t_now: float) -> float:
    """Predicts when a plan would end if execution started now.

    The approach, the executor's overheads, the wait for its start angle (a whole
    turn more if the angle comes round sooner than START_SLACK) and its traversal.

    Args:
        timing: The robot's timing model.
        model: The perceived turntable model.
        theta_start: The plan's start angle [rad].
        result: The plan (TraversalResult with approach and arrivals).
        t_now: Now [s, time.monotonic()].

    Returns:
        The end [s, time.monotonic()].
    """
    t_ready = t_now + EXEC_OVERHEAD + timing.path_duration(result.approach)
    ahead = ((theta_start - model.theta_at(t_ready)) * model.direction) % (2 * np.pi)
    wait = ahead / model.omega
    if wait < START_SLACK:  # a little late and the start angle is gone: a turn later
        wait += 2 * np.pi / model.omega  # (lab 2026-11-27: run 160444, +28 s)
    return t_ready + wait + float(result.arrivals[-1])


def accept_plan(clock: AttemptClock, theta, r) -> bool:
    """Checks whether a plan found ends in time (else it is logged as too late).

    Args:
        clock: The attempt's clock.
        theta: The plan's start angle [rad].
        r: The plan (TraversalResult).

    Returns:
        Whether it ends TIME_MARGIN before the attempt's limit.
    """
    end = predicted_end(clock.timing, clock.model, theta, r, time.monotonic())
    if end > clock.t_limit - TIME_MARGIN:
        clock.log.detail(f"  end angle {deg(r.theta_end if hasattr(r, 'theta_end') else 0.0)}: plan "
                  f"found, but predicted to end {end - clock.t_base:.0f} s after the start: too late")
        return False
    return True


def score_window(clock: AttemptClock, theta, r) -> float:
    """Decides how long to wait for other plans after the first accepted one.

    At most BW_SCORE_WINDOW, and never so long that this plan misses its start angle
    (its end would jump a turn) or the limit.

    Args:
        clock: The attempt's clock.
        theta: The first plan's start angle [rad].
        r: The first plan (TraversalResult).

    Returns:
        The wait [s] (may be negative: no wait).
    """
    now = time.monotonic()
    end = predicted_end(clock.timing, clock.model, theta, r, now)
    t_go = end - float(r.arrivals[-1])
    approach = clock.timing.path_duration(r.approach)
    to_start = t_go - (now + EXEC_OVERHEAD + approach)  # until its angle comes round
    return min(spinning.BW_SCORE_WINDOW, to_start - 1.0, clock.t_limit - TIME_MARGIN - end - 1.0)


def plan_queue(clock: AttemptClock, usable):
    """Orders the plans found into a priority queue: the robust and fast first.

    Groups in this order: [fast, far from singularities], [fast, near], [slow, far],
    [slow, near], and last, only for the worst case, the plans within
    QUEUE_LIMIT_NEAR of a joint limit (the executor's corrections could run them into
    it). Fast = predicted to end within a turn of the soonest plan; near a
    singularity = sigma_min below QUEUE_SINGULAR_NEAR. Inside a group: the largest
    least clearance beyond the hoop margin first, then the sooner end. Every plan
    gets predicted_end and queue_groups set (for log_queue).

    Args:
        clock: The attempt's clock.
        usable: The plans [(start angle [rad], TraversalResult with quality)].

    Returns:
        The same pairs, best first.
    """
    now = time.monotonic()
    period = 2 * np.pi / clock.model.omega
    items = []
    for theta, r in usable:
        r.predicted_end = predicted_end(clock.timing, clock.model, theta, r, now)
        items.append((theta, r))
    soonest = min(r.predicted_end for _, r in items)
    for _, r in items:
        sigma, room = r.quality
        r.queue_groups = (bool(room < QUEUE_LIMIT_NEAR),
                          bool(r.predicted_end > soonest + period),
                          bool(sigma < QUEUE_SINGULAR_NEAR))
    # inside a group: the most clearance (to 0.1 mm), then the sooner end
    return sorted(items, key=lambda u: (u[1].queue_groups,
                                        -round(u[1].min_clearance, 4), u[1].predicted_end))


class PlanCounter:
    """Numbers the planner's results as they come back and logs each one.

    Brief: one line per result ("plan N"): whether it is a plan and when it would end.
    The planner's own report follows as a detail. The number is kept on the result
    (``plan_number``) so that phase 3 can say which plan it runs.

    Attributes:
        clock: The attempt's clock (its log, the timing to predict the end).
        count: Results so far.
    """

    def __init__(self, clock: AttemptClock) -> None:
        """Start counting from 0."""
        self.clock, self.count = clock, 0

    def __call__(self, theta_end, r) -> None:
        """Number and log one result (the planner's progress callback)."""
        self.count += 1
        r.plan_number = self.count
        clock = self.clock
        head = f"  plan {self.count} (end angle {deg(theta_end)}):"
        if r.collision_free and getattr(r, "approach", None) is not None:
            end = predicted_end(clock.timing, clock.model, r.plan.theta_start, r, time.monotonic())
            late = end > clock.t_limit - TIME_MARGIN
            clock.log(f"{head} found, traversal {r.arrivals[-1]:.1f} s, would end "
                      f"{end - clock.t_base:.0f} s after the start"
                      + (" -- too late, not used" if late else ""))
        elif r.collision_free:
            clock.log(f"{head} no path (no clear approach to its waiting pose)")
        else:
            clock.log(f"{head} no path ({r.reason or 'collides'})")
        log_progress(clock.log, theta_end, r)


def log_progress(log: Log, theta_end, r) -> None:
    """Logs one end angle's result, as the planner reports it (a detail).

    Args:
        log: The run's log.
        theta_end: The end angle [rad].
        r: Its result (TraversalResult).
    """
    quality = getattr(r, "quality", None)
    log.detail(f"  end angle {deg(theta_end)}: "
        + (r.reason if r.collision_free and r.reason else
           'collision free' if r.collision_free else r.reason or 'collides')
        + f" ({r.seconds:.0f} s)"
        + (f"; score: Jacobian sigma_min {1000 * quality[0]:.1f} mm, joint-limit margin "
           f"{np.rad2deg(quality[1]):.1f} deg" if quality else ""))


def margins_from_perception(perception: PerceptionResult | None, calibration_sd: float,
                            model: TurntableModel, log: Log, record: dict) -> Margins | None:
    """Turns the run's uncertainties into the margins (k sigma), logged and recorded.

    Args:
        perception: Phase 1's result (the orbit fit's residuals and times), or None.
        calibration_sd: The camera calibration's error [m].
        model: The perceived turntable model (the task's reach).
        log: The run's log.
        record: The run's record (gets "margins").

    Returns:
        The margins, or None without a perception (the fixed margins then apply).
    """
    if perception is None:
        return None
    margins = Margins.from_fit(perception.xy_rmse_m, perception.yaw_rmse_rad, perception.times,
                               reach=SoftScene(model).task_reach(0.0),
                               calibration_sd=calibration_sd)
    log.detail(f"P2: margins from the uncertainties: {margins.describe()}")
    record["margins"] = {"hoop_puzzle_mm": 1000 * margins.hoop_puzzle,
                         "joint_limit_deg": float(np.rad2deg(margins.joint_limit)),
                         "sd_angle_deg": float(np.rad2deg(margins.sd_angle))}
    return margins


def screen_reachability(model: TurntableModel, log: Log, record: dict) -> None:
    """Screens the placement with the reachability map (tools/build_reachability_map.py).

    Skipped if the map file does not exist.

    Args:
        model: The perceived turntable model.
        log: The run's log.
        record: The run's record (gets "reachability").

    Raises:
        PhaseFailed: If the map says the placement is unreachable.
    """
    if not MAP_PATH.exists():
        return
    t_map = time.monotonic()
    reach_ok, reach_text = ReachabilityMap.load().check(model)
    log.detail(f"P2: reachability map ({1000 * (time.monotonic() - t_map):.0f} ms): {reach_text}")
    record["reachability"] = reach_text
    if not reach_ok:
        raise PhaseFailed(f"Unreachable: {reach_text}")


def log_puzzle(model: TurntableModel, t_base: float, log: Log) -> None:
    """Logs (brief) the time used so far and where the puzzle is.

    Args:
        model: The perceived turntable model.
        t_base: The program's start [s, time.monotonic()].
        log: The run's log.
    """
    ax = 1000 * np.asarray(model.axis_xy)
    log(f"  {time.monotonic() - t_base:.1f} s since the start; puzzle: turntable axis at "
        f"({ax[0]:.0f}, {ax[1]:.0f}) mm, the base {1000 * np.linalg.norm(model.base_offset):.0f} "
        f"mm off it, spin {'+1 (CCW)' if model.direction > 0 else '-1 (CW)'}, period "
        f"{2 * np.pi / model.omega:.1f} s")


def planning_deadline(t_base: float, t0: float, log: Log) -> float:
    """Computes until when planning may go on so that the rest can still end within RUN_LIMIT.

    Args:
        t_base: The program's start [s, time.monotonic()].
        t0: Now, the start of planning [s, time.monotonic()].
        log: The run's log.

    Returns:
        The deadline [s, time.monotonic()].

    Raises:
        PhaseFailed: If no time is left for planning.
    """
    plan_deadline = t_base + RUN_LIMIT - (APPROACH_MIN + TRAVERSAL_MIN + EXEC_OVERHEAD
                                          + TIME_MARGIN)
    log.detail(f"  time: {t0 - t_base:.1f} s used, planning may take up to {plan_deadline - t0:.1f} s "
        f"(a plan counts only if it is predicted to end within {RUN_LIMIT:.0f} s)")
    if plan_deadline <= t0:
        raise PhaseFailed("No safe path found in time: no time left for planning")
    return plan_deadline


def plan_attempt(kin, perception: PerceptionResult, calibration_sd: float, speed: float,
                 log: Log, record: dict, t_base: float) -> PlanningResult:
    """Runs phase 2: the plan for the attempt.

    The wire backwards in time from end angles (in parallel), then the approach from
    q_home clear of the swept volume. Planning stops when the rest could no longer
    finish within RUN_LIMIT of t_base; the plans found (the first one and those within
    its window) are put in a priority queue (plan_queue: robust before fast) and the
    first is taken.

    Args:
        kin: The robot's kinematics (ctu_crs.CRS93).
        perception: Phase 1's result (the turntable model and the fit's residuals).
        calibration_sd: The camera calibration's error [m].
        speed: The robot's speed setting (for the timing model).
        log: The run's log.
        record: The run's record (gets "margins", "reachability", "plan", "approach").
        t_base: The program's start [s, time.monotonic()].

    Returns:
        The plan (traversal steps without the start pose, approach via-points), a
        fine wire path for judging the ring's motion, and the predicted timing.

    Raises:
        PhaseFailed: If the placement is unreachable, no time is left, or no plan
            ends within RUN_LIMIT.
    """
    model = perception.model
    timing = RobotTiming(kin, speed)
    log_puzzle(model, t_base, log)
    margins = margins_from_perception(perception, calibration_sd, model, log, record)
    screen_reachability(model, log, record)
    angles = spinning.end_angles(model)
    log.detail(f"P2: backwards in time from {len(angles)} end angles "
        f"({', '.join(deg(a) for a in angles)}), {spinning.BW_WORKERS} processes, speed {speed}")
    t0 = time.monotonic()
    plan_deadline = planning_deadline(t_base, t0, log)
    clock = AttemptClock(timing, model, t_base, log)
    counter = PlanCounter(clock)
    theta_start, result = plan_spinning(
        kin, timing, model, progress=counter,
        approach_from=kin.q_home, deadline=plan_deadline,
        order=functools.partial(plan_queue, clock), margins=margins,
        accept=functools.partial(accept_plan, clock),
        window=functools.partial(score_window, clock))
    if result is None:
        raise PhaseFailed(f"No safe path found in time: no plan that ends within {RUN_LIMIT:.0f} s "
                          f"({counter.count} of {len(angles)} end angles finished in "
                          f"{time.monotonic() - t0:.0f} s of planning)")
    prediction = record_plan(clock, theta_start, result, t0, record)
    log_queue(getattr(result, "queue", None), t_base, log, record)
    if not record["plan"]["end_pose_waits"]:
        log.detail("  WARNING: no final pose stays clear of the turning puzzle: after the end the "
            "puzzle will hit the arm (harmless: hollow puzzle on foam, magnetic hoop)")

    log.detail("P2: approach q_home -> the waiting pose, clear of the swept volume")
    approach, how = result.approach, result.approach_how  # planned with the plan
    log.detail(f"  {how}")
    record["approach"] = how
    # The executor moves through the approach's pre-entry pose(s) to the plan's start and
    # sends the traversal steps (the first step is the start pose itself).
    plan = replace(result.plan, steps=result.plan.steps[1:],
                   approach=[np.asarray(q) for q in approach[1:-1]],
                   speed_sd=margins.sd_omega if margins is not None else None)
    # a fine path for judging the ring's motion
    return PlanningResult(plan, wire_path(4, result.entry), prediction)


def record_plan(clock: AttemptClock, theta_start: float, result, t0: float,
                record: dict) -> Prediction:
    """Logs and records the chosen plan and predicts its timing.

    Args:
        clock: The attempt's clock.
        theta_start: The plan's start angle [rad].
        result: The chosen plan (TraversalResult).
        t0: The start of planning [s, time.monotonic()].
        record: The run's record (gets "plan").

    Returns:
        The predicted timing, for phase 3's check of EXEC_OVERHEAD (when the
        prediction was made, its approach time and its start).
    """
    log, t_base = clock.log, clock.t_base
    record["plan"] = {"seconds": round(time.monotonic() - t0, 1), "theta_start": theta_start,
                      "waypoints": len(result.qs), "traversal_s": float(result.arrivals[-1]),
                      "entry_mm": 1000 * result.entry,
                      "soft_clearance_mm": 1000 * result.min_clearance,
                      "end_pose_waits": bool(getattr(result, "end_waits", True))}
    q_wait = np.asarray(result.qs[0], float)
    gap, pair = wait_gap(SoftScene(clock.model), q_wait)
    record["plan"].update(q_wait_deg=np.rad2deg(q_wait).round(2).tolist(),
                          wait_gap_mm=round(1000 * gap, 1), wait_gap_pair=list(pair))
    log.detail(f"  waiting pose {np.rad2deg(q_wait).round(1).tolist()} deg: least swept clearance "
        f"{mm(gap)} ({pair[0]} vs {pair[1]}; the hoop needs > {mm(WAIT_MARGIN)} from the "
        f"swept puzzle, the rest is beyond the scene's margins)")
    log.detail(f"  plan in {time.monotonic() - t0:.0f} s: start angle {deg(theta_start)}, "
        f"{len(result.qs)} waypoints, side {FACE_NAMES[result.face]}, entry {mm(result.entry)}, "
        f"traversal {result.arrivals[-1]:.1f} s, tilts "
        f"{np.round(np.rad2deg(result.orientations[:, 1])).astype(int).tolist()} deg, least "
        f"soft clearance {mm(result.min_clearance)}")
    t_pred = time.monotonic()
    end = predicted_end(clock.timing, clock.model, theta_start, result, t_pred)
    log.detail(f"  predicted end {end - t_base:.1f} s after the start (limit {RUN_LIMIT:.0f} s)")
    prediction = Prediction(
        end_s=round(end - t_base, 1), made_at_s=round(t_pred - t_base, 3),
        approach_model_s=round(clock.timing.path_duration(result.approach), 3),
        start_s=round(end - float(result.arrivals[-1]) - t_base, 3),
        plan_number=getattr(result, "plan_number", None))
    record["plan"].update(predicted_end_s=prediction.end_s, predicted_at_s=prediction.made_at_s,
                          approach_model_s=prediction.approach_model_s,
                          predicted_start_s=prediction.start_s)
    return prediction


def log_queue(queue, t_base: float, log: Log, record: dict) -> None:
    """Logs and records the plan queue (the first is the chosen one).

    Args:
        queue: plan_queue's result, or None (one worker: no queue).
        t_base: The program's start [s, time.monotonic()].
        log: The run's log.
        record: The run's record (its "plan" gets "queue").
    """
    if not queue:
        return
    log.detail(f"  the queue of {len(queue)} plan(s) (near the joint limits last; fast before "
        f"slow; far from singularities first; then the most clearance):")
    record["plan"]["queue"] = []
    for i, (theta_q, r) in enumerate(queue):
        near_limit, slow, singular = r.queue_groups
        sigma, room = r.quality
        log.detail(f"    {i + 1}. end angle {deg(r.theta_end)}: "
            f"{'slow' if slow else 'fast'}, {'NEAR' if singular else 'far from'} a "
            f"singularity (sigma_min {1000 * sigma:.1f} mm), "
            f"{'NEAR THE JOINT LIMITS, ' if near_limit else ''}joint room "
            f"{np.rad2deg(room):.1f} deg, least clearance {mm(r.min_clearance)} beyond "
            f"the margin, ends {r.predicted_end - t_base:.1f} s after the start")
        record["plan"]["queue"].append({
            "end_angle_deg": float(np.rad2deg(r.theta_end)), "slow": slow,
            "near_singularity": singular, "near_joint_limit": near_limit,
            "sigma_min_mm": 1000 * sigma, "joint_room_deg": float(np.rad2deg(room)),
            "clearance_mm": 1000 * r.min_clearance,
            "predicted_end_s": round(r.predicted_end - t_base, 1)})
