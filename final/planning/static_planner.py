"""The traversal of a puzzle at rest (turntable stopped): RRT moves between checkpoints.

Phase 2 (planning): planning.spinning uses it when the perceived turntable does not
turn (omega = 0). Its passes can follow a turning puzzle too, but the spinning puzzle
is planned by planning.backward. Checkpoints: the segment ends and `bend_points` on the bend. A checkpoint fixes only the
ring centre: the orientation is free on a grid (common.hoop_pose.orientation_grid) for
one leading side of the hoop. The selection (planning.selection) picks one configuration
per checkpoint; between consecutive ones a joint-space RRT (planning.rrt) finds the
moves, every edge timed from the start of the traversal and checked continuously
against the puzzle at the angle of that moment. A pair the RRT cannot connect is ruled
out and the selection runs again. With spin, the passes repeat with the new arrival
times; from the second pass on, each checkpoint's candidates are those within
WARM_RADIUS of the previous pass's configuration (so the passes converge and get cheap).
Finally random shortcuts over the whole path and one continuous check of the final
path with its real timing.

Checkpoint 0 is where the robot waits: its configuration must also clear the volume the
task sweeps in a full turn (choose_entry: the smallest entry distance where some
configuration can wait).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from common.contracts import Plan, PlanStep, PuzzlePath, TurntableModel
from common.hoop_pose import FACE_NAMES, FACES, candidates, orientation_grid, ring_in_flange
from planning.moves import TraversalResult, check_moves, waits_free
from planning.selection import Selector
from planning.soft_collision import SoftScene
from planning.wire import ENTRIES, end_pose_ok, wire_path

# Diagnostic hook, off by default: set to a callable (e.g. print) to get a line per
# timing pass and per RRT link.
PASS_LOG = None
MAX_SELECTIONS = 3000  # selections per pass (each rules out what it found colliding)
MAX_PASSES = 12  # fixed-point passes (arrival times <-> moving targets)
ARRIVAL_TOL = 1e-3  # s, the passes stop when no arrival time changes more
WARM_RADIUS = np.deg2rad(25.0)  # rad, warm start: largest joint change from the last pass


def choose_entry(kin, scene: SoftScene, model: TurntableModel, theta: float,
                 orientations: np.ndarray, faces: tuple[int, ...],
                 entries: tuple[float, ...] = ENTRIES) -> float | None:
    """Finds the smallest entry distance where some configuration can wait (waits_free).

    Args:
        kin: The robot's kinematics.
        scene: The soft model of the scene.
        model: The perceived turntable model.
        theta: Turntable angle at the start [rad].
        orientations: The ring orientations tried (common.hoop_pose.orientation_grid).
        faces: Leading sides of the hoop tried.
        entries: Entry distances tried, in order [m].

    Returns:
        The entry distance [m], or None if no configuration can wait at any.
    """
    for entry in entries:
        checkpoint = model.checkpoint_T(wire_path(0, entry), 0, theta)
        for face in faces:
            qs, _ = candidates(kin, checkpoint, orientations, face)
            if any(waits_free(scene, q, theta) for q in qs):
                return entry
    return None


def _checkpoint_candidates(kin, model: TurntableModel, path: PuzzlePath, i: int, theta: float,
                           orientations: np.ndarray, face: int) -> tuple[np.ndarray, np.ndarray]:
    """Finds the IK candidates at checkpoint i (at the end: only those meeting end_pose_ok).

    Returns:
        The configurations (M, 6) [rad] and their orientations (M, 3) [rad].
    """
    qs, os_ = candidates(kin, model.checkpoint_T(path, i, theta), orientations, face)
    if i == len(path.frames) - 1:
        to_puzzle = np.linalg.inv(model.puzzle_T(theta))
        keep = [end_pose_ok(to_puzzle @ kin.fk(q) @ ring_in_flange()) for q in qs]
        qs, os_ = qs[keep], os_[keep]
    return qs, os_


def plan_rrt(kin, timing, model: TurntableModel, theta_start: float, bend_points: int = 3,
             scene: SoftScene | None = None, orientations: np.ndarray | None = None,
             faces: tuple[int, ...] = FACES, q_start: np.ndarray | None = None,
             entries: tuple[float, ...] = ENTRIES, seed: int = 0) -> TraversalResult:
    """Plans the traversal with RRT moves between checkpoints (see the module docstring).

    Every leading face is planned; the collision-free one with the shortest
    traversal wins.

    Args:
        kin: The robot's kinematics (ctu_crs.CRS93).
        timing: The robot's timing model.
        model: The perceived turntable model.
        theta_start: Turntable angle at the start [rad].
        bend_points: Checkpoints on the bend (its two ends included).
        scene: The soft model of the scene (default: SoftScene(model)).
        orientations: Ring orientations tried (default orientation_grid()).
        faces: Leading sides of the hoop tried.
        q_start: The configuration before checkpoint 0 [rad] (default q_home).
        entries: Entry distances tried [m].
        seed: Seed of the RRT's random numbers (the same for every face).

    Returns:
        The best result; if no face is feasible, the first with every face's reason.
    """
    from planning import rrt as rrt_mod
    t_start = time.monotonic()
    scene = scene or SoftScene(model)
    q_start = np.asarray(kin.q_home if q_start is None else q_start, dtype=float)
    orientations = orientation_grid() if orientations is None else orientations
    results = []
    for face in faces:
        entry = choose_entry(kin, scene, model, theta_start, orientations, (face,), entries)
        if entry is None:
            r = TraversalResult(tier=0, checkpoints=0, feasible=False, face=face)
            r.reason = "no configuration can wait at the entry clear of the swept volume"
            results.append(r)
            continue
        r = _plan_rrt_face(kin, timing, model, theta_start, bend_points, scene, orientations,
                           face, entry, q_start, np.random.default_rng(seed), rrt_mod)
        r.entry = entry
        results.append(r)
    feasible = [r for r in results if r.feasible]
    if feasible:
        best = min(feasible, key=lambda r: (not r.collision_free, r.arrivals[-1]))
    else:
        best = results[0]
        best.reason = "; ".join(f"side {FACE_NAMES[r.face]}: {r.reason}" for r in results)
    best.seconds = time.monotonic() - t_start
    return best


@dataclass
class RrtFace:
    """What one face's planning shares: the scene and timing, the wire, the RRT.

    Pass 1 plans with the puzzle frozen at the start angle (all arrival times are
    still 0, the targets are computed for it); from pass 2 on, the links are checked
    with the turntable turning (the targets follow the arrivals).

    Attributes:
        kin: The robot's kinematics.
        timing: The robot's timing model.
        model: The perceived turntable model.
        theta_start: Turntable angle at the start [rad].
        scene: The soft model of the scene.
        path: The checkpoints (wire.wire_path with bend_points).
        orientations: Ring orientations tried.
        face: The leading side of the hoop.
        rng: The RRT's random numbers.
        rrt_mod: The RRT module (planning.rrt).
        frozen: Whether links are checked with the puzzle at the start angle.
    """

    kin: object
    timing: object
    model: TurntableModel
    theta_start: float
    scene: SoftScene
    path: PuzzlePath
    orientations: np.ndarray
    face: int
    rng: np.random.Generator
    rrt_mod: object
    frozen: bool = True

    @property
    def n(self) -> int:
        """Number of checkpoints."""
        return len(self.path.frames)

    def angle(self, t: float) -> float:
        """Returns the turntable angle [rad] at time t [s] after the start."""
        return self.theta_start + self.model.direction * self.model.omega * t

    def duration(self, a: np.ndarray, b: np.ndarray) -> float:
        """Duration of the move a -> b [s]."""
        return self.timing.move_duration(a, b)

    def link_angle(self, t: float) -> float:
        """Returns the angle [rad] links are checked at, time t [s] (frozen at the start in pass 1)."""
        return self.theta_start if self.frozen else self.angle(t)

    def edge_free(self, a: np.ndarray, b: np.ndarray, t: float) -> bool:
        """Checks whether the edge a -> b [rad] starting at t [s] is collision free (check_moves)."""
        omega = 0.0 if self.frozen else self.model.omega
        check = check_moves(self.scene, lambda s: self.link_angle(t + s), omega, self.timing,
                            np.array([a, b]), np.array([-1, 0]))[0][0]
        return not check.hits

    def config_free(self, q: np.ndarray, t: float) -> bool:
        """Checks whether q [rad] is collision free at time t [s]."""
        return self.scene.clearance(q, self.link_angle(t)).free

    def candidates(self, arrivals: np.ndarray, previous) -> tuple[list, list]:
        """Finds per checkpoint the IK candidates at its arrival.

        Args:
            arrivals: Arrival time at each checkpoint [s] (this pass's estimate).
            previous: The last pass's checkpoint configurations, or None (pass 1);
                with them only candidates within WARM_RADIUS are kept, if any.

        Returns:
            Per checkpoint the configurations and their orientations.
        """
        cands, cand_orients = [], []
        for i in range(self.n):
            qs, os_ = _checkpoint_candidates(self.kin, self.model, self.path, i,
                                             self.angle(arrivals[i]), self.orientations,
                                             self.face)
            if previous is not None and len(qs):  # warm start near the last pass
                near = np.abs(qs - previous[i]).max(axis=1) <= WARM_RADIUS
                if near.any():
                    qs, os_ = qs[near], os_[near]
            cands.append(qs)
            cand_orients.append(os_)
        return cands, cand_orients

    def _bad_nodes(self, cands, chosen, arrivals, node_free: dict) -> list:
        """Finds the chosen candidates that collide at their checkpoint (cached in node_free).

        Checkpoint 0 must also be a waiting pose (waits_free).

        Returns:
            [(checkpoint, candidate index)] of the colliding ones.
        """
        bad_nodes = []
        for k in range(self.n):
            key = (k, chosen[k])
            if key not in node_free:
                q, theta = cands[k][chosen[k]], self.angle(arrivals[k])
                node_free[key] = (waits_free(self.scene, q, theta) if k == 0
                                  else self.scene.clearance(q, theta).free)
            if not node_free[key]:
                bad_nodes.append(key)
        return bad_nodes

    def _link(self, cands, key, arrivals, links: dict):
        """Connects transition key = (k, candidate at k - 1, candidate at k) by RRT (cached in links).

        Returns:
            The link's waypoints, or None if the RRT did not connect it.
        """
        if key not in links:
            k = key[0]
            stats: dict = {}
            # Checked around this pass's arrival estimate, the time the
            # targets were computed for (pass 1: the puzzle at the start
            # angle); the final path is checked with its real timing.
            links[key] = self.rrt_mod.rrt(cands[k - 1][key[1]], cands[k][key[2]],
                                          self.kin.q_min, self.kin.q_max, self.duration,
                                          self.edge_free, t0=arrivals[k - 1], rng=self.rng,
                                          node_free=self.config_free, stats=stats)
            if PASS_LOG is not None:
                link = links[key]
                PASS_LOG(f"  link {k - 1}->{k} at t {arrivals[k - 1]:.1f} s: "
                         f"{'straight' if link is not None and len(link) == 2 else (f'{len(link)} waypoints' if link else 'NONE')}"
                         f", {stats['nodes']} nodes, {stats['edges']} edges checked, "
                         f"{stats['seconds']:.1f} s")
        return links[key]

    def select_and_connect(self, cands, arrivals, q_start, result: TraversalResult):
        """Selects a sequence and connects it by RRT links, ruling out what collides.

        Repeats until a sequence connects or MAX_SELECTIONS is reached; the counts
        go to result (selections, banned, ruled_out).

        Args:
            cands: Per checkpoint the candidates.
            arrivals: Arrival time at each checkpoint [s].
            q_start: The configuration before checkpoint 0 [rad].
            result: The result being built.

        Returns:
            (chosen indices or None, the links or None, the selector).
        """
        selector = Selector(cands, q_start)
        node_free: dict[tuple[int, int], bool] = {}
        links: dict[tuple[int, int, int], list[np.ndarray] | None] = {}
        chosen, segs = None, None
        result.ruled_out = result.banned = 0
        for result.selections in range(1, MAX_SELECTIONS + 1):
            chosen = selector.select()
            if chosen is None:
                break
            bad_nodes = self._bad_nodes(cands, chosen, arrivals, node_free)
            if bad_nodes:
                for k, i in bad_nodes:
                    selector.ban(k, i)
                result.banned += len(bad_nodes)
                continue
            segs, t, bad = [], 0.0, None
            for k in range(1, self.n):
                key = (k, chosen[k - 1], chosen[k])
                link = self._link(cands, key, arrivals, links)
                if link is None:
                    bad = key
                    break
                segs.append(link)
                t = self.rrt_mod.path_times(link, self.duration, t)[-1]
            if bad is None:
                break
            selector.forbid(*bad)
            result.ruled_out += 1
            segs = None
        return chosen, segs, selector

    def finish(self, waypoints, result: TraversalResult) -> TraversalResult:
        """Shortcuts the whole path at random, then checks it with its real timing.

        Args:
            waypoints: The joined links [rad].
            result: The result being built (gets qs, moves, arrivals, plan).

        Returns:
            The result.
        """
        waypoints = self.rrt_mod.shortcut(waypoints, self.duration, self.edge_free, rng=self.rng)
        qs = np.array(waypoints)
        result.feasible, result.qs = True, qs
        result.moves, result.arrivals = check_moves(self.scene, self.angle, self.model.omega,
                                                    self.timing, qs, np.zeros(len(qs), int))
        result.plan = Plan(
            feasible=result.collision_free,
            reason="" if result.collision_free else "collision along the final path",
            speed=float(getattr(self.timing, "speed", 0.0)), direction=self.model.direction,
            theta_start=self.theta_start, q_start=qs[0],
            steps=[PlanStep(index=i, q=qs[i], roll=0.0, t_rel=float(result.arrivals[i]),
                            margin=result.moves[i - 1].clearance if i else np.inf)
                   for i in range(len(qs))],
            min_margin=result.min_clearance)
        return result


def join_segments(segs) -> tuple[list, list[int]]:
    """Joins the links into one waypoint list.

    Args:
        segs: The links, each a list of waypoints from one checkpoint to the next.

    Returns:
        The waypoints, and the index of each checkpoint in them.
    """
    waypoints = [segs[0][0]]
    at_checkpoint = [0]
    for seg in segs:
        waypoints += list(seg[1:])
        at_checkpoint.append(len(waypoints) - 1)
    return waypoints, at_checkpoint


def _plan_rrt_face(kin, timing, model, theta_start, bend_points, scene, orientations, face,
                   entry, q_start, rng, rrt_mod) -> TraversalResult:
    """Runs plan_rrt for one leading face: passes until the arrival times settle."""
    path = wire_path(0, entry, bend_points)
    ctx = RrtFace(kin, timing, model, theta_start, scene, path, orientations, face, rng, rrt_mod)
    n = ctx.n
    result = TraversalResult(tier=0, checkpoints=n, feasible=False, face=face)
    arrivals = np.zeros(n)
    previous = None  # the last pass's checkpoint configurations
    for result.passes in range(1, MAX_PASSES + 1):
        ctx.frozen = result.passes == 1 and model.omega != 0.0
        cands, cand_orients = ctx.candidates(arrivals, previous)
        missing = [i for i, c in enumerate(cands) if len(c) == 0]
        if missing:
            result.reason = f"no IK solution within the limits at checkpoint(s) {missing}"
            return result
        chosen, segs, selector = ctx.select_and_connect(cands, arrivals, q_start, result)
        if segs is None:
            if chosen is None and not any(selector.ok[k].any() for k in range(n)):
                result.reason = "no collision-free candidate at the checkpoints"
            else:
                result.reason = "no sequence of checkpoints the RRT can connect"
            return result
        waypoints, at_checkpoint = join_segments(segs)
        previous = np.array([waypoints[i] for i in at_checkpoint])
        result.orientations = np.array([o[j] for o, j in zip(cand_orients, chosen)])
        new = np.array(rrt_mod.path_times(waypoints, ctx.duration))[at_checkpoint]
        done = np.max(np.abs(new - arrivals)) <= ARRIVAL_TOL
        if PASS_LOG is not None:
            PASS_LOG(f"rrt side {FACE_NAMES[face]} pass {result.passes}: checkpoint arrivals "
                     f"{np.round(new, 2).tolist()} (change {np.max(np.abs(new - arrivals)):.2f} "
                     f"s), {len(waypoints)} waypoints, {result.selections} selections, "
                     f"{result.banned} candidates and {result.ruled_out} links ruled out")
        arrivals = new
        if done or model.omega == 0.0:
            break
    return ctx.finish(waypoints, result)
