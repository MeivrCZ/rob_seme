"""Moves timed as the robot runs them and checked continuously against the soft model.

Phase 2 (planning): the collision check every planner uses for its moves. Every move is checked along its way: q(t) from the timing model; after each sample the
next one is placed so that no point of the arm can have moved further than the
clearance found (the joints' lever arms times their largest speed in the move profile,
plus the task's own motion if the turntable spins), so nothing can pass between two
samples. All collision checks use the soft model (planning.soft_collision.SoftScene,
boxes posed from the perceived TurntableModel, margins subtracted), never the
simulator's exact meshes.

Also the result type every planner returns (TraversalResult).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from common.contracts import Plan
from planning.soft_collision import SoftClearance, SoftScene
from planning.wire import SEGMENT_NAMES

SLACK = 1.15  # safety factor on the motion bound (the lever arms change during a step)
MAX_JOINT_STEP = np.deg2rad(5.0)  # rad, largest joint change between two samples
MIN_ALLOW = 0.0005  # m, a clearance below this counts as too close (steps would vanish)
# Experiment switch, off by default: bound each arm part's step by its own gap at its own
# speed (see _step). Sound, but no gain: the hoop is both the closest and the fastest
# part (the team's notes, Prokop/docs/PLANNER_EXPERIMENTS.md 9.11 in the repository).
PER_PART_STEP = False


@dataclass
class MoveCheck:
    """The check of the move into one checkpoint.

    Attributes:
        index: The checkpoint the move ends at.
        segment: Name of the wire segment it follows (wire.SEGMENT_NAMES).
        samples: Configurations checked along the move.
        clearance: Least soft clearance along the move, margins subtracted [m].
        hits: The pair that came too close, at the first such sample (empty: free).
        t_hit: Time of that sample [s], or None.
    """

    index: int
    segment: str
    samples: int
    clearance: float
    hits: list[tuple[str, str]]
    t_hit: float | None


@dataclass
class TraversalResult:
    """A planner's result: the plan and its checks (at one granularity tier).

    The planners and phase 2 attach further attributes later: end_waits and
    bisect_stats (planning.backward), quality, theta_end, approach, approach_how,
    candidates and queue (planning.spinning), predicted_end and queue_groups
    (planning.plan_attempt).

    Attributes:
        tier: Granularity tier of the checkpoints (wire.wire_points).
        checkpoints: Number of checkpoints.
        feasible: Whether IK was found for every checkpoint.
        reason: Why the plan failed, or a note.
        face: Leading side of the hoop (common.hoop_pose.FACES).
        passes: Timing passes run (planning.static_planner).
        ruled_out: Transitions ruled out because their move collides.
        banned: Candidates ruled out because they collide at their checkpoint.
        entry: Where the path starts before the open end [m].
        selections: Selections run (in the last pass).
        qs: Waypoint configurations (N, 6) [rad].
        orientations: Per checkpoint the ring's roll, tilt, tilt direction (N, 3) [rad].
        arrivals: Arrival at each waypoint [s after the first command; waypoint 0 at 0].
        moves: The check of every move.
        seconds: Planning time [s, wall clock].
        plan: The plan for the executor (contracts.Plan).
    """

    tier: int
    checkpoints: int
    feasible: bool
    reason: str = ""
    face: int = -1
    passes: int = 0
    ruled_out: int = 0
    banned: int = 0
    entry: float = 0.0
    selections: int = 0
    qs: np.ndarray | None = None
    orientations: np.ndarray | None = None
    arrivals: np.ndarray | None = None
    moves: list[MoveCheck] = field(default_factory=list)
    seconds: float = 0.0
    plan: Plan | None = None

    @property
    def collision_free(self) -> bool:
        """Whether IK was found everywhere and no move hits."""
        return self.feasible and all(not m.hits for m in self.moves)

    @property
    def min_clearance(self) -> float:
        """The least clearance of all moves [m] (inf without moves)."""
        return min((m.clearance for m in self.moves), default=np.inf)


def q_at(moves, q0: np.ndarray, t: float) -> np.ndarray:
    """Returns the configuration at a time of a schedule's moves.

    Args:
        moves: The timing model's moves, in order (each with t0 and q_at(t)).
        q0: Configuration before the first move [rad].
        t: Time [s], on the schedule's clock.

    Returns:
        The configuration [rad] (at rest before and between the moves).
    """
    q = q0
    for move in moves:
        if t < move.t0:
            break
        q = move.q_at(t)
    return q


def _step(t: float, end: float, allow, levers: np.ndarray, moves, rates,
          task_speed) -> float:
    """Finds the longest time step from t in which nothing moves further than allow.

    allow / levers / task_speed: one bound (a float, levers (6,)), or one per part
    (allows (P,), levers (P, 6), task speeds (P,)): each part may close in only by its
    own gap, at its own speed (the per-part bound: a far, fast part does not shorten
    the step of a near, slow one).

    Args:
        t: Current time [s].
        end: End of the move [s]; the step never goes past it.
        allow: Distance that may be closed [m].
        levers: Lever arms per joint [m] (SoftScene.lever_arms / part_lever_arms).
        moves: The schedule's moves.
        rates: Largest joint speeds of each move (6,) [rad/s].
        task_speed: Fastest speed of a task point [m/s] (0 if static).

    Returns:
        The step [s], at least 1e-5.
    """
    dt = end - t
    allow = np.atleast_1d(np.asarray(allow, float))
    levers = np.atleast_2d(levers)
    task_speed = np.broadcast_to(np.asarray(task_speed, float), allow.shape)
    for _ in range(4):  # the moves overlapping [t, t + dt] decide the speed
        active = [r for m, r in zip(moves, rates) if m.t0 < t + dt and m.t_end > t]
        rate = np.max(active, axis=0) if active else np.zeros(6)
        speed = SLACK * (levers @ rate) + task_speed
        limit = dt
        moving = speed > 0
        if moving.any():
            limit = float(np.min(allow[moving] / speed[moving]))
        if rate.max() > 0:
            limit = min(limit, MAX_JOINT_STEP / rate.max())
        if limit >= dt:
            break
        dt = limit
    return max(dt, 1e-5)


def check_moves(scene: SoftScene, angle: Callable[[float], float], omega: float, timing,
                qs: np.ndarray, segments: np.ndarray, swept: bool = False
                ) -> tuple[list[MoveCheck], np.ndarray]:
    """Times the moves through the checkpoints and checks each continuously (soft model).

    Args:
        scene: The soft model of the scene.
        angle: Turntable angle [rad] at a time [s] after the first command.
        omega: Turntable speed [rad/s] (0: static).
        timing: RobotTiming.
        qs: Configurations of the checkpoints (N, 6); the robot rests at qs[0].
        segments: Wire segment of the move into each checkpoint (N,).
        swept: Also keep clear of the volume the task sweeps in a full turn
            (moves made while the puzzle may be anywhere, e.g. the approach).

    Returns:
        The check of each move (N - 1) and the arrival times (N,) [s].
    """
    arrivals, moves = timing.schedule(qs[0], list(qs[1:]))
    arrivals = np.concatenate(([0.0], arrivals))
    # Largest joint speeds of each move: the trapezoid peaks at 1 / (T - tau) of the move.
    rates = [np.abs(m.q_to - m.q_from) / max(m.T - m.tau, 1e-9) for m in moves]
    task_speed = abs(omega) * scene.task_reach(angle(0.0)) if omega else 0.0
    checks = []
    for k in range(1, len(qs)):
        t, end = arrivals[k - 1], arrivals[k]
        samples, least, hits, t_hit = 0, np.inf, [], None
        while True:
            q = q_at(moves, qs[0], t)
            c = scene.clearance(q, angle(t))
            if swept:
                d, pair = scene.swept_clearance(q)
                if d < c.distance:
                    c = SoftClearance(d, pair, c.self_gap, c.self_pair)
            samples += 1
            least = min(least, c.distance)
            allow = min(c.distance, c.self_gap / 2)  # two parts close in on each other
            if allow < MIN_ALLOW:
                hits = [c.pair if c.distance <= c.self_gap / 2 else c.self_pair]
                t_hit = float(t)
                break
            if t >= end:
                break
            if PER_PART_STEP and c.part_gaps is not None:
                # Per part: each part's gap at its own speed (the task turns: every part
                # vs the task gets the task's speed), plus the arm against itself with
                # the whole arm's bound (both parts of a self pair move).
                gaps = c.part_gaps
                near = np.isfinite(gaps)
                L = scene.part_lever_arms(q)[near]
                allows = np.append(gaps[near], c.self_gap / 2)
                levers = np.vstack([L, scene.lever_arms(q)])
                tasks = np.append(np.full(int(near.sum()), task_speed), 0.0)
                if swept:  # the swept volume's distance is not per part: the whole arm
                    allows = np.append(allows, c.distance)
                    levers = np.vstack([levers, scene.lever_arms(q)])
                    tasks = np.append(tasks, task_speed)
                dt_step = _step(t, end, allows, levers, moves, rates, tasks)
            else:
                dt_step = _step(t, end, allow, scene.lever_arms(q), moves, rates, task_speed)
            t = min(t + dt_step, end)
        checks.append(MoveCheck(k, SEGMENT_NAMES[segments[k]], samples, float(least),
                                hits, t_hit))
    return checks, arrivals


# The hoop's margin against the volume the puzzle sweeps, for a pose the robot holds
# while the puzzle turns (the waiting pose). Larger than the hoop-puzzle margin: the
# whole turn passes the hoop, so the wobble of the turntable, the puzzle leaning on its
# foam, the robot's absolute accuracy and the bend's real shape all count at some angle.
# Lab 2026-12-01: three waiting poses with 6-9 mm (soft model) touched the puzzle (the
# open end slid across the hoop / ran into its side; the bend scraped through it); the
# next entry distance out had 22-23 mm in each case.
WAIT_MARGIN = 0.015  # m


def waits_free(scene: SoftScene, q: np.ndarray, theta: float) -> bool:
    """Checks whether the robot can hold q while the task turns (a waiting pose).

    Args:
        scene: The soft model of the scene.
        q: Configuration [rad].
        theta: Turntable angle now [rad].

    Returns:
        Whether q is free now and the hoop is WAIT_MARGIN clear of the volume the
        puzzle sweeps (the other bodies: the scene's margins).
    """
    return (scene.clearance(q, theta).free
            and scene.swept_clearance(q, hoop_puzzle_margin=WAIT_MARGIN)[0] > 0)


def wait_gap(scene: SoftScene, q: np.ndarray) -> tuple[float, tuple[str, str]]:
    """Measures a waiting pose's room against the volume the task sweeps (for the log).

    Args:
        scene: The soft model of the scene.
        q: Configuration [rad].

    Returns:
        The least swept clearance [m] with the hoop's margin 0 (the other bodies
        keep the scene's margins), and its pair.
    """
    return scene.swept_clearance(q, hoop_puzzle_margin=0.0)
