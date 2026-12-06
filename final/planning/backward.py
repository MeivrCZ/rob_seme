"""The spinning puzzle planned backwards in time from an end angle.

Phase 2 (planning): planning.spinning runs plan_backward for several end angles, one
process each. The robot can wait only at the start (checkpoint 0), so the free end of the problem
is the start, and the hard part (the end of the bend, the vertical run, the stem: the
turning top bar meets the forearm there) is at the end. So the search runs BACKWARDS
in time: it starts from the ring in the stem at t = 0 with the puzzle at an end angle
chosen so the top bar is out of the arm's way, and goes back checkpoint by checkpoint
down to checkpoint 0, which must be a waiting pose (clear of the swept volume). The
puzzle's angle there IS the start angle (the robot waits for it). Moves are
time-symmetric, so the same timing model and checks apply. Checkpoints fix only the
ring's position (the roll is free).

Between two checkpoints: binary subdivision. The straight
joint move between the ends of a stretch of wire; if it collides, its midpoint's ring
pose (the SE(3) geodesic midpoint relative to the puzzle) is projected perpendicularly
onto the wire (within the stretch), a stop is put there (position-only IK closest to
the move's midpoint) and both halves are done the same way, the later half first
(backwards in time: what is later stays fixed; the earlier start is re-solved at its
new time). Every accepted piece is one straight joint move: a polyline through the 4D
wire (space and time), refined only where a straight move cannot follow it. A stretch
that cannot be done from one start candidate is retried from the next (the retries
after a backtrack continue with the next ones).

The search is deterministic (no random numbers): the same inputs give the same plan,
unless the wall-clock limit BW_TOTAL_LIMIT cuts it short.
The experiment switches (ANALYTIC_RING, BISECT_TIME_CONVERGE) and the diagnostic
hooks (PASS_LOG, BISECT_LOG, TIME_RESIDUAL_LOG, ROOTS_LOG, ROOT_TRY_LOG, BW_ROOT_HINT)
are off by default; the team's notes (Prokop/docs/PLANNER_EXPERIMENTS.md in the
repository, section 9) describe the experiments made with them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from common.contracts import Plan, PlanStep, PuzzlePath, TurntableModel
from common.hoop_pose import ROLL_STEP, flange_target, orientation_grid, ring_in_flange
from common.se3 import se3_interpolate
from planning.moves import TraversalResult, check_moves, waits_free
from planning.soft_collision import SoftScene
from planning.wire import ENTRIES, checkpoint_arclengths, end_pose_ok, wire_frame_at, wire_path

# Experiment switch, off by default: the ring against the bar in closed form
# (SoftScene(analytic_ring=True)); tried and kept off (PLANNER_EXPERIMENTS.md 9.12).
ANALYTIC_RING = False
BW_ROOTS = 3  # final configurations tried per end angle
BW_TOTAL_LIMIT = 120.0  # s, per end angle
BW_TILT = np.deg2rad(20.0)  # rad, the default ring tilt at a checkpoint (any roll)
BW_END_CHECKED = 40  # final configurations (most clearance first) checked for waiting at the end
BW_END_STEP = np.deg2rad(5.0)  # rad, angle step of that check (a full turn)
BISECT_DEPTH = 8  # binary subdivision levels at most (a safety cap)
BISECT_MIN_SPACING = 0.010  # m of wire: a piece shorter than this is not split again
# (a smallest distance between the stops instead of a fixed depth; a 10 mm piece
# of the R50 bend is within s^2 / 8R = 0.25 mm of its chord)
# The time of a pose in the subdivision depends on its own move (solve_at's fixed point):
BISECT_TIME_ROUNDS = 2  # rounds of (time from the move, IK at that time)
# Experiment switch, off by default: iterate the fixed point until a further time
# correction moves the ring less than BISECT_TIME_TOL (at most BISECT_TIME_MAX_ROUNDS).
BISECT_TIME_CONVERGE = False
BISECT_TIME_TOL = 0.0005  # m
BISECT_TIME_MAX_ROUNDS = 20
BISECT_WIDE_TILT = np.deg2rad(50.0)  # rad, the grid fallback's largest tilt (every direction; as TILTS)
BISECT_IK_TRIES = 12  # nearest IK solutions checked for collisions at a stop
BISECT_START_CLEARANCE = 0.005  # m: start poses with this much clearance are preferred
BISECT_DISTINCT = np.deg2rad(5.0)  # rad: candidates closer than this are the same branch
BISECT_WIRE_STEP = 0.002  # m, the wire sampled for the perpendicular projection
BISECT_END_GAP = 0.005  # m, a projected stop keeps this far from the stretch's ends
AT_CHECKPOINT = 0.005  # m, a pose with the ring centre this close has reached a checkpoint
ARRIVALS = 3  # different arrivals tried at a checkpoint before backtracking further
BISECT_ALTERNATIVES = ARRIVALS  # start candidates tried per checkpoint (the retries)
DIFFERENT = (0.3, np.deg2rad(10.0))  # s, rad: an arrival this different is a new one

# Diagnostic hooks, all off by default: set to callables (e.g. print) to watch the
# search; they do not change it. BW_ROOT_HINT does: it reorders the roots (experiments).
PASS_LOG = None  # called with a line per stretch tried
BISECT_LOG = None  # called with a line per subdivision failure
TIME_RESIDUAL_LOG = None  # called with the ring's offset from its wire point at its time [m]
ROOTS_LOG = None  # called with the ranked final configurations
ROOT_TRY_LOG = None  # called with (index, q_root) when a root is tried
BW_ROOT_HINT = None  # a configuration [rad]: the root nearest to it is tried first


@dataclass
class BackwardSearch:
    """What one backward search shares: the scene and the timing, the wire laid out
    from the largest entry, the orientations, the result being built.

    Times are relative to the end: t = 0 at the final checkpoint, earlier poses at
    t < 0.

    Attributes:
        kin: The robot's kinematics (ctu_crs.CRS93).
        timing: The robot's timing model.
        model: The perceived turntable model.
        theta_end: Turntable angle at the end (t = 0) [rad].
        scene: The soft model of the scene.
        face: Leading side of the hoop (-1 or 1, common.hoop_pose.FACES).
        q_lo, q_hi: The joint limits shrunk by the joint margin [rad].
        entry: The largest entry distance (the wire is laid out from it) [m].
        stops: The possible checkpoints 0: (entry distance [m], arclength [m]), nearest first.
        path: The checkpoints (from the largest entry).
        arclength: Distance along the wire of every checkpoint [m].
        grid: The orientation grid (roll, tilt, tilt direction) [rad].
        rolls: The rolls about the ring axis tried [rad].
        roll_R: The rotation about z of every roll.
        wide: The grid's orientations up to BISECT_WIDE_TILT, one roll each.
        to_ring: The ring (hoop_center) in the flange frame.
        flange_of_ring: Its inverse.
        wire_s: The wire's samples for the projection, every BISECT_WIRE_STEP [m].
        wire_pts: Their points, puzzle frame (n, 3) [m].
        orient0: The default orientation recorded per checkpoint.
        result: The result being built.
        stats: Counts: "pieces" (straight moves accepted), "fallback",
            "early_backtracks".
        fail: Why the last subdivision failed ("start": no start pose), or None.
    """

    kin: object
    timing: object
    model: TurntableModel
    theta_end: float
    scene: SoftScene
    face: int
    q_lo: np.ndarray
    q_hi: np.ndarray
    entry: float
    stops: list[tuple[float, float]]
    path: PuzzlePath
    arclength: np.ndarray
    grid: np.ndarray
    rolls: np.ndarray
    roll_R: list[np.ndarray]
    wide: list[np.ndarray]
    to_ring: np.ndarray
    flange_of_ring: np.ndarray
    wire_s: np.ndarray
    wire_pts: np.ndarray
    orient0: np.ndarray
    result: TraversalResult
    stats: dict = field(default_factory=lambda: {"pieces": 0, "fallback": 0,
                                                 "early_backtracks": 0})
    fail: str | None = None

    @staticmethod
    def create(kin, timing, model: TurntableModel, theta_end: float, bend_points: int,
               scene: SoftScene | None, face: int, joint_margin: float) -> "BackwardSearch":
        """Sets up the search.

        The wire is laid out from the LARGEST entry: checkpoint 0 may be any of the
        entry distances (the ring leaves the bar back along the straight top-bar
        axis; the start angle, which decides where a pose can wait, is known only at
        the end).

        Args:
            kin: The robot's kinematics.
            timing: The robot's timing model.
            model: The perceived turntable model.
            theta_end: Turntable angle at the end [rad].
            bend_points: Checkpoints on the bend (its two ends included).
            scene: The soft model of the scene, or None (a restricted one is built).
            face: Leading side of the hoop.
            joint_margin: Room every configuration keeps from the joint limits [rad].

        Returns:
            The search.
        """
        scene = scene or SoftScene(model, restricted=True, analytic_ring=ANALYTIC_RING)
        grid = orientation_grid()
        to_ring = ring_in_flange()
        rolls = np.arange(-np.pi, np.pi, ROLL_STEP)
        entry = max(ENTRIES)
        path = wire_path(0, entry, bend_points)
        arclength = checkpoint_arclengths(0, entry, bend_points)
        result = TraversalResult(tier=0, checkpoints=len(path.frames), feasible=False, face=face)
        result.entry = entry
        tilts = sorted(set(np.round(grid[:, 1], 9)), key=lambda a: abs(a - BW_TILT))
        wire_s = np.arange(0.0, arclength[-1] + 1e-9, BISECT_WIRE_STEP)
        return BackwardSearch(
            kin=kin, timing=timing, model=model, theta_end=theta_end, scene=scene, face=face,
            q_lo=kin.q_min + joint_margin, q_hi=kin.q_max - joint_margin, entry=entry,
            stops=[(e, entry - e) for e in sorted(ENTRIES)], path=path, arclength=arclength,
            grid=grid, rolls=rolls,
            roll_R=[np.array([[np.cos(r), -np.sin(r), 0.0], [np.sin(r), np.cos(r), 0.0],
                              [0.0, 0.0, 1.0]]) for r in rolls],
            wide=[o for o in grid if o[1] <= BISECT_WIDE_TILT + 1e-9
                  and np.isclose(o[0], grid[0, 0])],  # one roll each (the roll is looped)
            to_ring=to_ring, flange_of_ring=np.linalg.inv(to_ring), wire_s=wire_s,
            wire_pts=np.array([wire_frame_at(x, entry)[:3, 3] for x in wire_s]),
            orient0=grid[np.isclose(grid[:, 1], tilts[0])][0], result=result)

    @property
    def n(self) -> int:
        """Number of checkpoints."""
        return len(self.path.frames)

    def in_room(self, q) -> bool:
        """Whether q is within the joint limits shrunk by the margin."""
        return bool(np.all(q >= self.q_lo) and np.all(q <= self.q_hi))

    def angle(self, t: float) -> float:
        """Returns the turntable angle [rad] at time t [s] (t <= 0; the end at t = 0)."""
        return self.theta_end + self.model.direction * self.model.omega * t

    def duration(self, a, b):
        """Returns the duration [s] of the move a -> b [rad]."""
        return self.timing.move_duration(a, b)

    def move_free(self, a, b, t):
        """Checks whether the move a -> b [rad] starting at t [s] (forward in time) is
        collision free (continuously, check_moves)."""
        check = check_moves(self.scene, lambda s: self.angle(t + s), self.model.omega,
                            self.timing, np.array([a, b]), np.array([-1, 0]))[0][0]
        return not check.hits

    def waiting_entry(self, q, t):
        """Finds the entry distance whose checkpoint 0 the ring is at, if q can wait there.

        Args:
            q: Configuration [rad].
            t: Its time [s].

        Returns:
            The entry distance [m] if the ring is within AT_CHECKPOINT of one of the
            checkpoints 0 and q is a waiting pose (waits_free); else None.
        """
        ring = self.kin.fk(q) @ self.to_ring
        P = self.model.puzzle_T(self.angle(t))
        for e, s0 in self.stops:
            if np.linalg.norm(ring[:3, 3] - (P @ wire_frame_at(s0, self.entry))[:3, 3]) \
                    <= AT_CHECKPOINT:
                return e if waits_free(self.scene, q, self.angle(t)) else None
        return None

    # --- the subdivision ---

    def project(self, ring_world, t, s_lo, s_hi) -> float:
        """Projects the ring centre perpendicularly onto the wire within (s_lo, s_hi).

        Args:
            ring_world: The ring centre, robot frame [m].
            t: Its time [s] (the puzzle's angle).
            s_lo, s_hi: The stretch [m of wire].

        Returns:
            The arclength [m] of the foot of the perpendicular; the middle of the
            stretch if the closest sample is at an end of it (no foot inside: the
            subdivision would stall).
        """
        local = (np.linalg.inv(self.model.puzzle_T(self.angle(t)))
                 @ np.append(ring_world, 1.0))[:3]
        inside = (self.wire_s > s_lo + BISECT_END_GAP) & (self.wire_s < s_hi - BISECT_END_GAP)
        if not inside.any():
            return 0.5 * (s_lo + s_hi)
        idx = np.flatnonzero(inside)
        best = idx[int(np.argmin(np.linalg.norm(self.wire_pts[idx] - local, axis=1)))]
        if best in (idx[0], idx[-1]):
            return 0.5 * (s_lo + s_hi)
        return float(self.wire_s[best])

    def ring_in_puzzle(self, q, t) -> np.ndarray:
        """Returns the ring's pose (hoop_center) in the puzzle frame for q [rad] at time t [s]."""
        return np.linalg.inv(self.model.puzzle_T(self.angle(t))) @ self.kin.fk(q) @ self.to_ring

    def carried(self, q_next, t_next, s_next, s_point) -> np.ndarray:
        """Carries q_next's ring orientation (puzzle frame) along the wire to s_point.

        The orientation is turned with the wire's frame from s_next to s_point.

        Args:
            q_next: Configuration [rad].
            t_next: Its time [s].
            s_next: Its arclength [m].
            s_point: The arclength to carry it to [m].

        Returns:
            The rotation (3, 3) in the puzzle frame.
        """
        R_next = self.ring_in_puzzle(q_next, t_next)[:3, :3]
        F_next = wire_frame_at(s_next, self.entry)[:3, :3]
        F_here = wire_frame_at(s_point, self.entry)[:3, :3]
        return F_here @ F_next.T @ R_next

    def _target(self, spec, t, p_local, F_local):
        """Returns the flange target of an orientation spec at a wire point at time t.

        Args:
            spec: ("R", rotation in the puzzle frame) or ("grid", roll, tilt, tilt
                direction) [rad].
            t: Time [s] (the puzzle's angle).
            p_local: The wire point, puzzle frame [m].
            F_local: The checkpoint frame there, puzzle frame.
        """
        P = self.model.puzzle_T(self.angle(t))
        if spec[0] == "R":
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = spec[1], p_local
            return P @ T @ self.flange_of_ring
        _, roll, tilt, direction = spec
        return flange_target(P @ F_local, roll, self.face, tilt, direction)

    def _time_fixed_point(self, x, spec, target, q_next, t_next, t_guess):
        """Solves a candidate's time, which depends on its own move to q_next (fixed point).

        BISECT_TIME_ROUNDS rounds of (time from the move, IK nearest x at that time),
        or with BISECT_TIME_CONVERGE until a further time correction moves the ring's
        target by less than BISECT_TIME_TOL.

        Args:
            x: The candidate [rad].
            spec: Its orientation spec (see _target).
            target: The flange target of a spec at a time, at this wire point.
            q_next: The later configuration [rad].
            t_next: Its time [s].
            t_guess: The first estimate of the candidate's time [s].

        Returns:
            (the candidate or None if no IK in the joint room, the time solved for [s]).
        """
        t_solved = t_guess
        for _ in range(BISECT_TIME_MAX_ROUNDS if BISECT_TIME_CONVERGE else BISECT_TIME_ROUNDS):
            tx = t_next - self.duration(x, q_next)
            if BISECT_TIME_CONVERGE and np.linalg.norm(
                    (target(spec, tx) @ self.to_ring)[:3, 3]
                    - (target(spec, t_solved) @ self.to_ring)[:3, 3]) < BISECT_TIME_TOL:
                break
            sols = [y for y in self.kin.ik(target(spec, tx)) if self.in_room(y)]
            if not sols:
                return None, t_solved
            x = min(sols, key=lambda y: float(np.abs(y - x).max()))
            t_solved = tx
        return x, t_solved

    def _group_candidates(self, group, target, q_next, t_next, q_ref, t_guess, start_of):
        """Finds the nearest BISECT_IK_TRIES free solutions of one orientation group.

        Solutions closer than BISECT_DISTINCT to a kept one count as the same branch.
        Each is timed by its move to q_next.

        Returns:
            [(q [rad], t [s], distance from q_ref [rad], clearance [m])].
        """
        cands = [(x, spec) for spec in group
                 for x in self.kin.ik(target(spec, t_guess)) if self.in_room(x)]
        cands.sort(key=lambda c: float(np.abs(c[0] - q_ref).max()))
        here = []
        for x, spec in cands:
            if len(here) >= BISECT_IK_TRIES:
                break
            if any(np.abs(x - y).max() < BISECT_DISTINCT for y, *_ in here):
                continue  # the same branch as one already kept
            x, t_solved = self._time_fixed_point(x, spec, target, q_next, t_next, t_guess)
            if x is None:
                continue
            tx = t_next - self.duration(x, q_next)
            if TIME_RESIDUAL_LOG is not None:  # the ring off its wire point at tx
                TIME_RESIDUAL_LOG(float(np.linalg.norm(
                    (target(spec, tx) @ self.to_ring)[:3, 3]
                    - (target(spec, t_solved) @ self.to_ring)[:3, 3])))
            c = self.scene.clearance(x, self.angle(tx))
            if not c.free:
                continue
            if start_of == 0 and self.waiting_entry(x, tx) is None:
                continue
            here.append((x, tx, float(np.abs(x - q_ref).max()), min(c.distance, c.self_gap)))
        return here

    def solve_at(self, s_point, q_next, t_next, q_ref, start_of=None, preferred=(), alt=0):
        """Finds a configuration with the ring on the wire at s_point, timed to reach (q_next, t_next).

        Position only, in the joint room, collision free at its time, the IK closest
        to q_ref. Orientations: the preferred ones (rotations in the puzzle frame, the
        roll about the ring axis free), then the grid up to BISECT_WIDE_TILT in every
        tilt direction. With start_of = 0: checkpoint 0 (any entry distance, a
        waiting pose).

        The candidates (the nearest BISECT_IK_TRIES free solutions per place, distinct
        branches) are ranked: those with at least BISECT_START_CLEARANCE first, the
        closest to q_ref first; then the rest, the most clearance first (a pose
        nearly touching makes every move from it touch at once: seed 1's jog).

        Args:
            s_point: Arclength of the wire point [m] (ignored with start_of = 0).
            q_next: The later configuration [rad].
            t_next: Its time [s].
            q_ref: The configuration the IK should be close to [rad].
            start_of: 0 for checkpoint 0, else None.
            preferred: Rotations (puzzle frame) tried first.
            alt: Which of the ranked candidates (0: the best; the retries take the
                next ones).

        Returns:
            (q [rad], t [s]), or None if there are not more than alt candidates.
        """
        points = [s0 for _, s0 in self.stops] if start_of == 0 else [s_point]
        ranked = []
        # Cheap first (the profile: 4000 IK calls per pose, 78 % of the time): the
        # preferred orientations, the wide grid only if they give too few; the
        # candidates generated once at the first time estimate, the time's fixed
        # point refined only for the candidates used, each with its own orientation.
        t_guess = t_next - self.duration(q_ref, q_next)
        for sp in points:
            p_local = wire_frame_at(sp, self.entry)[:3, 3]
            F_local = wire_frame_at(sp, self.entry)

            def target(spec, t, p_local=p_local, F_local=F_local):
                """The flange target of an orientation spec at this wire point at time t."""
                return self._target(spec, t, p_local, F_local)
            groups = ([("R", R @ Rr) for R in preferred for Rr in self.roll_R],
                      [("grid", float(r), float(o[1]), float(o[2]))
                       for o in self.wide for r in self.rolls])
            for group in groups:
                if not group:
                    continue
                here = self._group_candidates(group, target, q_next, t_next, q_ref, t_guess,
                                              start_of)
                roomy = sorted((h for h in here if h[3] >= BISECT_START_CLEARANCE),
                               key=lambda h: h[2])
                tight = sorted((h for h in here if h[3] < BISECT_START_CLEARANCE),
                               key=lambda h: -h[3])
                ranked += roomy + tight
                if len(ranked) > alt:
                    break  # enough from the preferred ones: the grid is not needed
            if len(ranked) > alt:
                break  # the nearest entry that works (checkpoint 0)
        if alt < len(ranked):
            return ranked[alt][0], ranked[alt][1]
        return None

    def bisect(self, s_a, q_next, t_next, s_next, depth, k_start=None, q_ref=None,
               preferred=(), alt=0):
        """Finds a forward path from the ring at s_a to (q_next, t_next) by binary subdivision.

        The start's IK is the one closest to q_ref (default q_next); its orientation:
        the preferred ones, then q_next's carried along the wire, then the grid. If
        the straight move collides, the stretch is split at the projected midpoint
        and the later half is done first (see the module docstring).

        Args:
            s_a: Arclength of the stretch's start [m].
            q_next: The configuration at its end [rad].
            t_next: Its time [s].
            s_next: Arclength of the stretch's end [m].
            depth: Subdivision levels left (BISECT_DEPTH at the top).
            k_start: 0 if the stretch starts at checkpoint 0, else None.
            q_ref: The configuration the start's IK should be close to [rad].
            preferred: Rotations (puzzle frame) tried first for the start.
            alt: The start candidate (top level only; see solve_at).

        Returns:
            [(q [rad], t [s]), ...] forward in time, or None.
        """
        start = self.solve_at(s_a, q_next, t_next, q_next if q_ref is None else q_ref,
                              start_of=k_start,
                              preferred=list(preferred) + [self.carried(q_next, t_next, s_next, s_a)],
                              alt=alt if depth == BISECT_DEPTH else 0)
        if start is None:
            if depth == BISECT_DEPTH:  # no pose at the stretch's start at all
                self.fail = "start"
            if BISECT_LOG is not None:
                BISECT_LOG(f"{'  ' * (BISECT_DEPTH - depth)}no free IK on the wire at "
                           f"s {1000 * s_a:.0f} mm (stretch to {1000 * s_next:.0f} mm)")
            return None
        q_a, t_a = start
        if self.move_free(q_a, q_next, t_a):
            self.stats["pieces"] += 1
            return [(q_a, t_a), (q_next, t_next)]
        if BISECT_LOG is not None:
            chk = check_moves(self.scene, lambda x: self.angle(t_a + x), self.model.omega,
                              self.timing, np.array([q_a, q_next]), np.array([-1, 0]))[0][0]
            BISECT_LOG(f"{'  ' * (BISECT_DEPTH - depth)}straight s {1000 * s_a:.0f} -> "
                       f"{1000 * s_next:.0f} mm collides: {chk.hits[0] if chk.hits else '?'}"
                       f" at {chk.t_hit or 0:.2f} s of {self.duration(q_a, q_next):.2f} s")
        if depth == 0 or s_next - s_a < 2.0 * BISECT_MIN_SPACING:
            return None  # the halves would be shorter than the smallest spacing
        # The midpoint in task space: the ring's pose relative to the puzzle
        # halfway along the geodesic Ta exp(1/2 log(Ta^-1 Tb)); its position
        # projected perpendicularly onto the wire, its orientation tried first.
        q_mid = 0.5 * (q_a + q_next)
        t_mid = t_a + 0.5 * self.duration(q_a, q_next)
        L_mid = se3_interpolate(self.ring_in_puzzle(q_a, t_a),
                                self.ring_in_puzzle(q_next, t_next), 0.5)
        ring_world = (self.model.puzzle_T(self.angle(t_mid)) @ L_mid)[:3, 3]
        s_m = self.project(ring_world, t_mid, s_a, s_next)
        later = self.bisect(s_m, q_next, t_next, s_next, depth - 1, q_ref=q_mid,
                            preferred=[L_mid[:3, :3]])
        if later is None:
            return None
        q_m, t_m = later[0]
        earlier = self.bisect(s_a, q_m, t_m, s_m, depth - 1, k_start, q_ref=q_a)
        if earlier is None:
            return None
        return earlier + later[1:]

    # --- the search ---

    def stays_free(self, q) -> bool:
        """Checks whether q [rad] stays free for a whole turn after the end (the robot stays put),
        every BW_END_STEP."""
        return all(self.scene.clearance(q, self.angle(0.0) + self.model.direction * a).free
                   for a in np.arange(BW_END_STEP, 2 * np.pi, BW_END_STEP))

    def roots(self) -> list[tuple]:
        """Finds and ranks the roots: the free final configurations.

        The ring must be low enough and not too low (end_pose_ok). Those that stay
        free while the puzzle turns come first (of the BW_END_CHECKED with the most
        clearance; if none exists, the plan is made anyway and phase 2 warns: the
        puzzle is hollow plastic on foam, the hoop magnetic), then the most clearance
        first.

        Returns:
            [(clearance [m], q [rad], orientation, waits)].
        """
        final = self.model.checkpoint_T(self.path, self.n - 1, self.angle(0.0))
        roots = []
        for o in self.grid:
            for q in self.kin.ik(flange_target(final, float(o[0]), self.face, float(o[1]),
                                               float(o[2]))):
                if not self.in_room(q):
                    continue
                ring = self.kin.fk(q) @ self.to_ring
                if not end_pose_ok(np.linalg.inv(self.model.puzzle_T(self.angle(0.0))) @ ring):
                    continue
                c = self.scene.clearance(q, self.angle(0.0))
                if c.free:
                    roots.append((c.distance, q, o))
        roots.sort(key=lambda r: -r[0])
        waiting = {i for i in range(min(BW_END_CHECKED, len(roots)))
                   if self.stays_free(roots[i][1])}
        order = sorted(range(len(roots)), key=lambda i: (i not in waiting, i))
        roots = [roots[i] + (i in waiting,) for i in order]
        if BW_ROOT_HINT is not None:  # diagnostics: the root nearest the hint first
            roots.sort(key=lambda r: float(np.abs(r[1] - BW_ROOT_HINT).max()))
        if ROOTS_LOG is not None:
            ROOTS_LOG(roots)
        return roots

    def _back_one(self, k, q_from, t_from, tried_k):
        """Goes back from (q_from, t_from) at checkpoint k + 1 to checkpoint k by subdivision.

        The stretch's start candidates are tried in turn (the retries after a
        backtrack continue with the next ones); a path counts only if its arrival
        differs (DIFFERENT) from those tried before. Deterministic.

        Args:
            k: The checkpoint to go back to.
            q_from: The configuration at checkpoint k + 1 [rad].
            t_from: Its time [s].
            tried_k: The arrivals at k tried so far [(q, t)].

        Returns:
            The path [(q, t), ...] forward in time, or None.
        """
        s_from = self.arclength[k + 1]
        for alt in range(len(tried_k), BISECT_ALTERNATIVES):
            self.fail = None
            segment = self.bisect(self.arclength[k], q_from, t_from, s_from, BISECT_DEPTH,
                                  k_start=0 if k == 0 else None, alt=alt)
            if PASS_LOG is not None:
                PASS_LOG(f"  back to checkpoint {k} by subdivision (start "
                         f"candidate {alt + 1}) from t {t_from:.2f} s: "
                         + ("NOT found" if segment is None else
                            f"{len(segment) - 1} straight move(s), reached at t "
                            f"{segment[0][1]:.2f} s"))
            if segment is not None and all(
                    abs(segment[0][1] - a[1]) > DIFFERENT[0]
                    or np.abs(segment[0][0] - a[0]).max() > DIFFERENT[1]
                    for a in tried_k if a is not None):
                return segment
            if self.fail == "start":  # no further candidate at the start
                self.stats["early_backtracks"] += 1
                break
        return None

    def search_root(self, q_root, o_root, t_wall: float):
        """Searches back from one root down to checkpoint 0, backtracking.

        At most ARRIVALS different arrivals are tried per checkpoint before going
        back up one; the search stops after BW_TOTAL_LIMIT since t_wall.

        Args:
            q_root: The final configuration [rad].
            o_root: Its orientation.
            t_wall: The planning's start [s, time.monotonic()].

        Returns:
            (segments, arrivals) per checkpoint, or None (this root failed, or the
            time is over).
        """
        n = self.n
        segments = {}  # checkpoint k -> its path to checkpoint k + 1's arrival
        tried = {k: [] for k in range(n - 1)}
        k = n - 2
        arrival = {n - 1: ((q_root, 0.0), o_root)}
        while 0 <= k < n - 1:
            if time.monotonic() - t_wall > BW_TOTAL_LIMIT:
                break
            if len(tried[k]) >= ARRIVALS:
                tried[k] = []
                k += 1
                if k >= n - 1:
                    break
                continue
            (q_from, t_from), _ = arrival[k + 1]
            segment = (self._back_one(k, q_from, t_from, tried[k]) if BISECT_DEPTH > 0
                       else None)
            if segment is None:
                tried[k] = [None] * ARRIVALS
                continue
            tried[k].append(segment[0])
            segments[k] = segment
            arrival[k] = (segment[0], self.orient0)
            k -= 1
            if k >= 0:
                tried[k] = []
        return (segments, arrival) if k < 0 else None

    def assemble(self, segments, arrival, root_waits: bool, t_wall: float):
        """Assembles the plan from the segments.

        Forward order, time shifted so checkpoint 0 is at t = 0, every move checked
        with its real timing.

        Args:
            segments: Per checkpoint k its path to checkpoint k + 1 (search_root).
            arrival: Per checkpoint ((q, t), orientation) (search_root).
            root_waits: Whether the final pose stays free while the puzzle turns.
            t_wall: The planning's start [s, time.monotonic()].

        Returns:
            (start angle [rad], result).
        """
        model, result = self.model, self.result
        waypoints = list(segments[0])
        for j in range(1, self.n - 1):
            waypoints += segments[j][1:]
        t0 = waypoints[0][1]
        theta_start = self.angle(t0)
        result.entry = self.waiting_entry(*waypoints[0])  # the entry the plan waits at
        result.end_waits = root_waits  # whether the final pose stays free while it turns

        def fwd(t: float) -> float:
            """Turntable angle at time t after the start (forward in time)."""
            return theta_start + model.direction * model.omega * t

        # No global shortcut pass: the subdivision's pieces are straight moves
        # already (it rechecked the whole path per shortcut: ~30 % of the time).
        qs = np.array([q for q, _ in waypoints])
        result.bisect_stats = dict(self.stats)
        result.feasible, result.qs = True, qs
        result.orientations = np.array([arrival[j][1] for j in range(self.n)])
        result.moves, result.arrivals = check_moves(self.scene, fwd, model.omega, self.timing,
                                                    qs, np.zeros(len(qs), int))
        result.plan = Plan(
            feasible=result.collision_free,
            reason="" if result.collision_free else "collision along the final path",
            speed=float(getattr(self.timing, "speed", 0.0)), direction=model.direction,
            theta_start=theta_start, q_start=qs[0],
            steps=[PlanStep(index=i, q=qs[i], roll=0.0, t_rel=float(result.arrivals[i]),
                            margin=result.moves[i - 1].clearance if i else np.inf)
                   for i in range(len(qs))],
            min_margin=result.min_clearance)
        result.seconds = time.monotonic() - t_wall
        return theta_start, result


def plan_backward(kin, timing, model: TurntableModel, theta_end: float,
                  bend_points: int = 3, scene: SoftScene | None = None, face: int = -1,
                  joint_margin: float = 0.0) -> tuple[float | None, TraversalResult]:
    """Plans the spinning traversal backwards in time from the end angle (see the module docstring).

    The best BW_ROOTS roots are tried in turn; the first that leads back to a
    waiting pose gives the plan.

    Args:
        kin: The robot's kinematics (ctu_crs.CRS93).
        timing: The robot's timing model.
        model: The perceived turntable model.
        theta_end: Turntable angle at the end of the traversal [rad].
        bend_points: Checkpoints on the bend (its two ends included).
        scene: The soft model of the scene, or None (a restricted one is built).
        face: Leading side of the hoop.
        joint_margin: Every configuration keeps this from the joint limits [rad]
            (planning.uncertainty: room for the executor's corrections); the IK
            filters are the limits shrunk by it.

    Returns:
        The start angle (the puzzle's angle when the robot leaves checkpoint 0) and the
        result (qs, arrivals from t = 0 at checkpoint 0, plan); (None, result) if none.
    """
    t_wall = time.monotonic()
    search = BackwardSearch.create(kin, timing, model, theta_end, bend_points, scene, face,
                                   joint_margin)
    roots = search.roots()
    for i_root, (_, q_root, o_root, root_waits) in enumerate(roots[:BW_ROOTS]):
        if ROOT_TRY_LOG is not None:
            ROOT_TRY_LOG(i_root, q_root)
        found = search.search_root(q_root, o_root, t_wall)
        if found is not None:
            return search.assemble(*found, root_waits, t_wall)
    result = search.result
    result.reason = (f"backwards from end angle {np.rad2deg(theta_end):.0f} deg: no way back to "
                     f"a waiting pose ({len(roots)} final configurations)")
    result.seconds = time.monotonic() - t_wall
    return None, result
