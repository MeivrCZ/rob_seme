"""The spinning puzzle: the end angles planned (in parallel), the plans scored and chosen.

Phase 2 (planning), called by planning.plan_attempt. plan_spinning plans backwards in time from several end angles (planning.backward), one
process each; the first usable plan (collision free, with an approach) opens a window
for the others; the usable ones are then ordered (by the caller's order, or by
_plan_rank). With the turntable stopped it plans with planning.static_planner instead.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

from common.contracts import TurntableModel
from planning.approach import plan_approach
from planning.backward import ANALYTIC_RING, BW_TOTAL_LIMIT, plan_backward
from planning.moves import TraversalResult
from planning.soft_collision import SoftScene
from planning.static_planner import plan_rrt

# --- When to start: the end angles (the backward planner) and the start angles (at rest) ---
#
# One start angle per placement: the robot waits at checkpoint 0 (clear of the swept
# volume) until the puzzle comes round to it, at most one turn. Rotating the whole
# scene about the robot axis maps plans onto each other, so the end angles are taken
# relative to where the puzzle faces the robot.

BW_END_ANGLES = 6  # end angles tried (the top bar away from the robot first, 30 deg apart)
START_STEP = np.deg2rad(30.0)  # rad, spacing of the start (and end) angles tried
TRAVERSAL_GUESS = 7.0  # s, typical traversal (centres the start angles)


def facing_angle(model: TurntableModel) -> float:
    """Finds the turntable angle at which the puzzle's open end (its +x) points at the robot.

    Args:
        model: The perceived turntable model.

    Returns:
        The angle [rad], in (-pi, pi].
    """
    theta = 0.0
    for _ in range(4):  # the puzzle origin moves with theta when the base is off the axis
        T = model.puzzle_T(theta)
        theta += np.arctan2(-T[1, 3], -T[0, 3]) - np.arctan2(T[1, 0], T[0, 0])
    return float(np.arctan2(np.sin(theta), np.cos(theta)))


def start_angles(model: TurntableModel, traversal: float = TRAVERSAL_GUESS,
                 count: int = 12, step: float = START_STEP) -> list[float]:
    """Lists the start angles to try (the planner for a stopped turntable), best first.

    The puzzle should face the robot about half way through the traversal, so
    the first candidate is the facing angle minus half the traversal's turn;
    then alternately later and earlier ones, `step` apart (`count` cover a
    full turn with the default step).

    Args:
        model: The perceived turntable model.
        traversal: Expected duration of the traversal [s].
        count: Angles returned.
        step: Spacing of the angles [rad].

    Returns:
        The angles [rad], each in (-pi, pi].
    """
    centre = facing_angle(model) - model.direction * model.omega * traversal / 2
    out = [centre]
    for k in range(1, count):
        out.append(centre + (k + 1) // 2 * step * (1 if k % 2 else -1))
    return [float(np.arctan2(np.sin(a), np.cos(a))) for a in out]


def end_angles(model: TurntableModel, count: int = BW_END_ANGLES,
               step: float = START_STEP) -> list[float]:
    """Lists the end angles to try (the backward planner), best first.

    The top bar pointing away from the robot first, then alternately later and
    earlier ones, `step` apart.

    Args:
        model: The perceived turntable model.
        count: Angles returned.
        step: Spacing of the angles [rad].

    Returns:
        The angles [rad], each in (-pi, pi].
    """
    away = facing_angle(model) + np.pi
    out = [away] + [away + (k + 1) // 2 * step * (1 if k % 2 else -1) for k in range(1, count)]
    return [float(np.arctan2(np.sin(a), np.cos(a))) for a in out]


def plan_spinning(kin, timing, model: TurntableModel, candidates: list[float] | None = None,
                  bend_points: int = 3, q_start: np.ndarray | None = None,
                  progress: Callable[[float, TraversalResult], None] | None = None,
                  workers: int | None = None, approach_from: np.ndarray | None = None,
                  deadline: float | None = None,
                  rank: Callable[[float, TraversalResult], tuple] | None = None,
                  margins=None,
                  order: Callable[[list], list] | None = None,
                  accept: Callable[[float, TraversalResult], bool] | None = None,
                  window: Callable[[float, TraversalResult], float] | None = None
                  ) -> tuple[float | None, TraversalResult | None]:
    """Plans the traversal of a spinning puzzle at its start angle.

    With the turntable turning: planning.backward from the end angles (in parallel
    with workers > 1); stopped: planning.static_planner from the start angles.

    Args:
        kin: The robot's kinematics (ctu_crs.CRS93); the worker processes make
            their own.
        timing: The robot's timing model.
        model: The (fitted) turntable model; its omega and direction are used.
        candidates: Spinning: END angles to try in order (default end_angles(model):
            plan_backward, the start angle follows). Static: start angles (default
            the first of start_angles(model)).
        bend_points: Checkpoints on the bend (plan_rrt: RRT between checkpoints).
        q_start: Static: where the robot starts [rad] (default q_home).
        progress: Called with (start angle, the last tier's result) per candidate.
        workers: Spinning: end angles planned at the same time, one process each
            (the first collision-free plan wins; 1 = one after another; default
            BW_WORKERS).
        approach_from: Spinning: if given (e.g. q_home), a plan counts only if
            plan_approach also finds the approach from there to its waiting pose
            (result.approach, result.approach_how); else the next end angle.
        deadline: Spinning, parallel: time [s, time.monotonic()] by which the
            choice is made (the workers are stopped then); also clamps the
            BW_SCORE_WINDOW after the first usable plan.
        accept: Spinning, parallel: whether a usable plan counts (e.g. it ends in
            time); one that does not is ignored.
        window: Spinning, parallel: how long [s] to wait for other plans after the
            first accepted one (default BW_SCORE_WINDOW), clamped by deadline.
        margins: planning.uncertainty.Margins (the hoop-puzzle and joint-limit
            margins from the run's uncertainties); default the fixed ones.
        rank: Spinning, parallel: sort key (largest best) of (start angle, result)
            for choosing between the usable plans (ignored with order); default
            _plan_rank (distance from the joint limits and singularities).
        order: Spinning, parallel: takes the usable plans [(start angle, result)] and
            returns them as a priority queue, best first (the chosen one; the queue is
            result.queue); instead of rank.

    Returns:
        The start angle and the collision-free result, or (None, None).
    """
    scene = _margin_scene(model, margins)
    joint_margin = margins.joint_limit if margins is not None else 0.0
    if model.omega:  # backwards in time from the end angles; the start angle falls out
        angles = end_angles(model) if candidates is None else list(candidates)
        workers = BW_WORKERS if workers is None else workers
        if workers > 1:
            return _plan_backward_parallel(timing, model, angles, bend_points, workers,
                                           progress, approach_from, deadline, rank, margins, order,
                                           accept, window)
        for theta_end in angles:
            theta, result = plan_backward(kin, timing, model, theta_end,
                                          bend_points=bend_points, scene=scene,
                                          joint_margin=joint_margin)
            _with_approach(kin, timing, model, theta, result, approach_from, scene)
            if progress is not None:
                progress(theta_end, result)
            if _usable(theta, result, approach_from):
                return theta, result
        return None, None
    for theta in (start_angles(model, count=1) if candidates is None else candidates):
        result = plan_rrt(kin, timing, model, theta, bend_points=bend_points, scene=scene,
                          q_start=q_start)
        if progress is not None:
            progress(theta, result)
        if result.collision_free:
            return theta, result
    return None, None


BW_WORKERS = BW_END_ANGLES  # processes planning end angles at the same time (~300 MB each)


# --- Choosing between finished plans: distance from singularities and joint limits ---
#
# When several end angles give a plan, take the one with the most leeway from the
# singularities. The executor corrects every step by numerical IK
# (the flange pose rotated with the turntable): near a singularity a small correction
# needs large joint changes, and the aborts so far were joint-limit violations. So a
# plan is scored by the worst, along its whole path (every PLAN_SCORE_STEP of joint
# motion), of (1) the smallest singular value of the flange Jacobian, its rotation rows
# scaled by PLAN_SCORE_LENGTH so they compare with metres, and (2) the smallest distance
# of any joint from its limits. Plans keeping PLAN_MIN_LIMIT_MARGIN come first; among
# them the largest (1) wins. The others get BW_SCORE_WINDOW after the first usable plan
# (clamped by BW_TOTAL_LIMIT), or until all end angles are done.

BW_SCORE_WINDOW = 15.0  # s after the first usable plan to wait for others
PLAN_SCORE_LENGTH = 0.1  # m, scale of the Jacobian's rotation rows (the hoop's lever)
PLAN_SCORE_STEP = np.deg2rad(2.0)  # rad, sampling along the path
PLAN_MIN_LIMIT_MARGIN = np.deg2rad(10.0)  # rad, joint-limit room a correction may need


def plan_quality(kin, qs: np.ndarray) -> tuple[float, float]:
    """Scores a plan by its worst distance from the singularities and the joint limits.

    Args:
        kin: The robot's kinematics (q_min, q_max, and the Jacobian).
        qs: The waypoints [rad]; sampled every PLAN_SCORE_STEP along the straight
            joint moves between them.

    Returns:
        The smallest scaled Jacobian singular value [m] (rotation rows times
        PLAN_SCORE_LENGTH) and the smallest joint-limit margin [rad] over the path.
    """
    from common.ik import jacobian_finite_forward_differences
    qs = np.asarray(qs, float)
    samples = [qs[0]]
    for a, b in zip(qs, qs[1:]):
        n = max(1, int(np.ceil(np.abs(b - a).max() / PLAN_SCORE_STEP)))
        samples += [a + (b - a) * (j / n) for j in range(1, n + 1)]
    sigma, margin = np.inf, np.inf
    for q in samples:
        J = jacobian_finite_forward_differences(kin, q).copy()
        J[3:] *= PLAN_SCORE_LENGTH
        sigma = min(sigma, float(np.linalg.svd(J, compute_uv=False)[-1]))
        margin = min(margin, float(np.min(np.minimum(q - kin.q_min, kin.q_max - q))))
    return sigma, margin


def _plan_rank(result) -> tuple:
    """Returns the sort key (largest best) of a scored plan: enough joint-limit room
    first, then the singular value, then the room."""
    sigma, margin = result.quality
    return (margin >= PLAN_MIN_LIMIT_MARGIN, sigma, margin)


def _with_approach(kin, timing, model, theta, result, approach_from, scene=None) -> None:
    """Plans the approach to a collision-free result's waiting pose (with approach_from).

    Sets result.approach and result.approach_how. A plan without an approach does
    not count (_usable), so another end angle is tried (before this, the first plan
    whose waiting pose could not be approached made the whole placement unreachable).
    """
    if approach_from is None or theta is None or not result.collision_free:
        return
    approach, how = plan_approach(kin, scene or SoftScene(model), model, theta, timing,
                                  approach_from, result.qs[0], result.entry)
    result.approach, result.approach_how = approach, how
    if approach is None:
        result.reason = f"plan found, but no approach: {how}"


def _usable(theta, result, approach_from) -> bool:
    """Checks whether a result is a plan (collision free, with an approach if one is required)."""
    return (theta is not None and result.collision_free
            and (approach_from is None or getattr(result, "approach", None) is not None))


def _margin_scene(model, margins) -> SoftScene:
    """Builds the soft scene with the run's hoop-puzzle margin (planning.uncertainty)."""
    # restricted: only the pairs that can touch (validated against the exact meshes:
    # 0 missed collisions in 4130 poses near the task; the team's notes,
    # Prokop/docs/PLANNER_EXPERIMENTS.md 9.11 in the repository)
    if margins is None:
        return SoftScene(model, restricted=True, analytic_ring=ANALYTIC_RING)
    return SoftScene(model, hoop_puzzle_margin=margins.hoop_puzzle, restricted=True,
                     analytic_ring=ANALYTIC_RING)


def _backward_job(job):
    """Plans one end angle in a worker process (its own kinematics; see plan_spinning).

    Args:
        job: (timing, model, theta_end, bend_points, index, approach_from, margins).

    Returns:
        (theta_end, start angle or None, result); a usable result carries its quality.
    """
    timing, model, theta_end, bend_points, _index, approach_from, margins = job
    from ctu_crs import CRS93
    kin = CRS93(tty_dev=None)
    scene = _margin_scene(model, margins)
    theta, result = plan_backward(kin, timing, model, theta_end, bend_points=bend_points,
                                  scene=scene,
                                  joint_margin=margins.joint_limit if margins else 0.0)
    _with_approach(kin, timing, model, theta, result, approach_from, scene)
    if _usable(theta, result, approach_from):
        result.quality = plan_quality(kin, result.qs)
    return theta_end, theta, result


def _plan_backward_parallel(timing, model, angles, bend_points, workers, progress,
                            approach_from=None, deadline=None, rank=None, margins=None,
                            order=None, accept=None, window=None):
    """Runs plan_backward for the end angles in `workers` processes.

    The first usable plan (collision free, with an approach if approach_from is
    given, and accepted) opens a window for the others; when it closes (or the
    limit comes) the workers are stopped and the usable plans are ordered (order,
    else rank, else _plan_rank). Arguments as in plan_spinning.

    Returns:
        The best plan's start angle and result (with candidates and queue), or
        (None, None).
    """
    import multiprocessing
    jobs = [(timing, model, a, bend_points, i, approach_from, margins)
            for i, a in enumerate(angles)]
    import os
    pool = multiprocessing.get_context("spawn").Pool(
        max(1, min(workers, len(jobs), os.cpu_count() or 1)))
    t0 = time.monotonic()
    limit = min(t0 + BW_TOTAL_LIMIT, np.inf if deadline is None else deadline)
    usable, deadline = [], limit
    try:
        results = pool.imap_unordered(_backward_job, jobs)
        for _ in jobs:
            try:
                theta_end, theta, result = results.next(
                    timeout=max(0.0, deadline - time.monotonic()))
            except multiprocessing.TimeoutError:
                break  # the window (or the limit) is over: the others are stopped
            if progress is not None:
                progress(theta_end, result)
            result.theta_end = theta_end
            if _usable(theta, result, approach_from) and (accept is None
                                                           or accept(theta, result)):
                usable.append((theta, result))
                if len(usable) == 1:  # the first: the others get the window
                    wait = BW_SCORE_WINDOW if window is None else window(theta, result)
                    deadline = min(time.monotonic() + max(0.0, wait), limit)
        if not usable:
            return None, None
        if order is not None:
            queue = order(usable)
        else:
            queue = sorted(usable, key=(lambda u: rank(*u)) if rank is not None
                           else (lambda u: _plan_rank(u[1])), reverse=True)
        theta, best = queue[0]
        best.candidates = [(r.theta_end, r.quality) for _, r in usable]
        best.queue = queue
        return theta, best
    finally:
        pool.terminate()
        pool.join()
