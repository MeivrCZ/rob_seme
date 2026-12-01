"""Moves timed as the robot runs them and checked continuously against the soft model.

Every move is checked along its way: q(t) from the timing model; after each sample the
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
PER_PART_STEP = False  # each part's gap at its own speed (see _step): sound, but no gain (the hoop is the closest and the fastest part; 9.11)


@dataclass
class MoveCheck:
    """The check of the move into one checkpoint."""

    index: int  # the checkpoint the move ends at
    segment: str  # the wire segment it follows
    samples: int
    clearance: float  # m, least soft clearance along the move (margins subtracted)
    hits: list[tuple[str, str]]  # the pair that came too close, at the first such sample
    t_hit: float | None  # s, time of that sample


@dataclass
class TraversalResult:
    """The plan and its checks at one granularity tier."""

    tier: int
    checkpoints: int
    feasible: bool  # IK found for every checkpoint
    reason: str = ""
    face: int = -1  # leading side of the hoop (FACES)
    passes: int = 0
    ruled_out: int = 0  # transitions ruled out because their move collides
    banned: int = 0  # candidates ruled out because they collide at their checkpoint
    entry: float = 0.0  # m, where the path starts before the open end
    selections: int = 0  # selections run (in the last pass)
    qs: np.ndarray | None = None  # (N, 6)
    orientations: np.ndarray | None = None  # (N, 3): roll, tilt, tilt direction [rad]
    arrivals: np.ndarray | None = None  # s after the first command, checkpoint 0 at 0
    moves: list[MoveCheck] = field(default_factory=list)
    seconds: float = 0.0
    plan: Plan | None = None

    @property
    def collision_free(self) -> bool:
        """Whether IK was found everywhere and no move hits."""
        return self.feasible and all(not m.hits for m in self.moves)

    @property
    def min_clearance(self) -> float:
        """The least clearance of all moves [m]."""
        return min((m.clearance for m in self.moves), default=np.inf)


def q_at(moves, q0: np.ndarray, t: float) -> np.ndarray:
    """Configuration at time t of a schedule's moves (at rest before / between)."""
    q = q0
    for move in moves:
        if t < move.t0:
            break
        q = move.q_at(t)
    return q


def _step(t: float, end: float, allow, levers: np.ndarray, moves, rates,
          task_speed) -> float:
    """Longest time step from t in which nothing moves further than allow [s].

    allow / levers / task_speed: one bound (a float, levers (6,)), or one per part
    (allows (P,), levers (P, 6), task speeds (P,)): each part may close in only by its
    own gap, at its own speed (the per-part bound: a far, fast part does not shorten
    the step of a near, slow one)."""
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
    """Whether the robot can hold q while the task turns: free now, and the hoop
    WAIT_MARGIN clear of the volume the puzzle sweeps (the rest: the scene's margins)."""
    return (scene.clearance(q, theta).free
            and scene.swept_clearance(q, hoop_puzzle_margin=WAIT_MARGIN)[0] > 0)


def wait_gap(scene: SoftScene, q: np.ndarray) -> tuple[float, tuple[str, str]]:
    """A waiting pose's room: the least swept clearance with the hoop's margin 0 (the
    other bodies keep the scene's margins) [m] and the pair (for the log)."""
    return scene.swept_clearance(q, hoop_puzzle_margin=0.0)
