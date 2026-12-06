"""The approach: from q_home to the waiting pose, clear of the turning task.

Phase 2 (planning): every plan found by the backward planner needs this approach
(planning.spinning), or it does not count. The approach (q_home -> the waiting pose at checkpoint 0) must stay clear of the
task whatever its angle. The cell walls and the camera bar are out of reach in any
configuration and the move from q_home to the task does not come near the table, so
only the task counts: each of its parts (turntable, base with the puzzle's foot,
stem, vertical run + jog, bend, top bar) sweeps a ring about the turntable axis in a
full turn, with an inner and an outer radius and a height range. A ring does not
depend on the angle, and the distance of an arm box from it is a few vectorised
numbers. Checkpoint 0 can lie inside a ring (e.g. the top bar's), so the approach is
home -> a pre-pre-entry pose outside the rings (checked against the rings) ->
checkpoint 0 (a few cm, checked with the full swept volume). The arm against itself is
checked every APPROACH_SELF_STEP.
"""

from __future__ import annotations

import numpy as np

from common.contracts import TurntableModel
from common.hoop_pose import ring_in_flange
from common.se3 import rotation_about
from planning.moves import SLACK, check_moves
from planning.soft_collision import SoftScene
from planning.wire import wire_path

# The rings: (name, prefixes of the obstacle boxes in it); () is the turntable itself.
APPROACH_RING_GROUPS = (
    ("turntable", ()), ("base", ("base", "puzzle_foot")),  # the foot sits in the base
    ("stem", ("puzzle_stem",)),
    ("vertical run and jog", ("puzzle_vertical_run", "puzzle_jog")),
    ("bend", ("puzzle_bend",)), ("top bar", ("puzzle_top_bar",)))
# Directions of a pre-pre-entry pose from the ring at checkpoint 0 (pre_pre_directions).
PRE_PRE_DIRECTIONS = ("toward the robot", "outward", "up", "outward and up", "back",
                      "back and up", "toward the robot and up")
APPROACH_MIN_GAP = 0.003  # m, the approach need not squeeze: a smaller ring gap is blocked
APPROACH_LAST_MAX = np.deg2rad(40.0)  # rad, longest last move (pre-pre-entry -> waiting pose)
# The pre-pre-entry pose fixes only the ring's position (a via point): orientations
# around the waiting pose's own, roll about the ring axis x tilt about two horizontals.
PRE_PRE_ROLLS = np.deg2rad(np.arange(0.0, 360.0, 30.0))
PRE_PRE_TILTS = np.deg2rad([-25.0, 0.0, 25.0])
PRE_PRE_DISTANCES = (0.05, 0.10, 0.15)  # m, how far a pre-pre-entry pose is from the ring
APPROACH_SELF_STEP = np.deg2rad(5.0)  # rad, self-collision samples along an approach move
_SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])  # box corners


def _corners(boxes) -> np.ndarray:
    """Returns the corners (n, 8, 3) [m] of soft boxes (soft_collision.Boxes)."""
    return boxes.c[:, None] + np.einsum("nij,nkj->nki", boxes.R, _SIGNS[None] * boxes.h[:, None])


class ApproachRings:
    """The rings the task's parts sweep about the turntable axis (see the module docstring).

    Attributes:
        scene: The soft model of the scene.
        axis: The turntable axis, (x, y) in the robot frame [m].
        names: The rings' names (APPROACH_RING_GROUPS).
        r_in, r_out: Inner and outer radius of each ring [m].
        z0, z1: Lowest and highest point of each ring [m].
        leaves: The arm's leaf boxes (indices into the scene's arm boxes).
        margin: The scene's margin of the arm against the task [m].
    """

    def __init__(self, scene: SoftScene) -> None:
        """Measures the rings of the scene's task parts about the turntable axis.

        Args:
            scene: The soft model of the scene (its obstacles posed at angle 0;
                the rings do not depend on the angle).
        """
        self.scene = scene
        axis = np.asarray(scene.model.axis_xy, float)
        self.axis = axis
        obs = scene.obstacle_boxes(0.0)
        n = len(scene._obs_leaves)
        names = [str(x) for x in scene.obs.name[:n]]
        corners_obs = _corners(type(obs)(obs.c[:n], obs.R[:n], obs.h[:n]))
        corners_tt = _corners(scene._tt_boxes)
        self.names, rows = [], []
        for name, prefixes in APPROACH_RING_GROUPS:
            if not prefixes:
                cs = corners_tt
            else:
                idx = [k for k, nm in enumerate(names) if nm.startswith(prefixes)]
                cs = corners_obs[idx]
            r = np.linalg.norm(cs[..., :2] - axis, axis=2)  # (boxes, 8)
            centre = cs.mean(axis=1)[:, :2]
            rho = np.linalg.norm(cs[..., :2] - centre[:, None], axis=2).max(axis=1)
            r_in = max(0.0, float((np.linalg.norm(centre - axis, axis=1) - rho).min()))
            rows.append((r_in, float(r.max()), float(cs[..., 2].min()), float(cs[..., 2].max())))
            self.names.append(name)
        self.r_in, self.r_out, self.z0, self.z1 = (np.array(c) for c in zip(*rows))
        self.leaves = scene._arm_leaves
        self.margin = scene.margin

    def clearance(self, q: np.ndarray) -> tuple[float, str]:
        """Measures the arm's least gap to the rings.

        Args:
            q: Configuration [rad].

        Returns:
            The gap [m] (margin subtracted, a lower bound; <= 0: too close) and the
            name of the ring.
        """
        arm = self.scene.arm_boxes(q)
        sub = type(arm)(arm.c[self.leaves], arm.R[self.leaves], arm.h[self.leaves])
        cs = _corners(sub)  # (n, 8, 3)
        centre = sub.c[:, :2]
        rho = np.linalg.norm(cs[..., :2] - centre[:, None], axis=2).max(axis=1)
        dc = np.linalg.norm(centre - self.axis, axis=1)
        d_lo = np.maximum(0.0, dc - rho)[:, None]  # nearest a box can come to the axis
        d_hi = np.linalg.norm(cs[..., :2] - self.axis, axis=2).max(axis=1)[:, None]
        z_lo, z_hi = cs[..., 2].min(axis=1)[:, None], cs[..., 2].max(axis=1)[:, None]
        radial = np.maximum(self.r_in[None] - d_hi, d_lo - self.r_out[None])
        vertical = np.maximum(self.z0[None] - z_hi, z_lo - self.z1[None])
        gaps = np.maximum(radial, vertical) - self.margin  # (boxes, rings)
        a, b = np.unravel_index(int(np.argmin(gaps)), gaps.shape)
        return float(gaps[a, b]), self.names[b]

    def move_free(self, a: np.ndarray, b: np.ndarray) -> tuple[bool, float]:
        """Checks the straight joint move a -> b against the rings, continuously.

        The next sample is no further than the gap allows (the lever arms bound how
        far any arm point moves).

        Args:
            a, b: Configurations [rad].

        Returns:
            Whether the move keeps more than APPROACH_MIN_GAP, and its least gap [m].
        """
        a, b = np.asarray(a, float), np.asarray(b, float)
        dq = np.abs(b - a)
        u, least = 0.0, np.inf
        while True:
            q = a + min(u, 1.0) * (b - a)
            gap, _ = self.clearance(q)
            least = min(least, gap)
            if gap <= APPROACH_MIN_GAP:
                return False, least
            if u >= 1.0:
                return True, least
            reach = float(self.scene.lever_arms(q) @ dq)  # metres per unit of u
            u += gap / (SLACK * max(reach, 1e-9))

    def self_free(self, a: np.ndarray, b: np.ndarray, theta: float = 0.0) -> bool:
        """Checks the arm against itself along a -> b, every APPROACH_SELF_STEP.

        Args:
            a, b: Configurations [rad].
            theta: Turntable angle [rad] (the scene's query needs one; the self
                gap does not depend on it).

        Returns:
            Whether no sample has the arm touching itself.
        """
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(np.ceil(np.abs(b - a).max() / APPROACH_SELF_STEP)))
        return all(self.scene.clearance(a + (b - a) * (k / n), theta).self_gap > 0
                   for k in range(n + 1))


def plan_approach(kin, scene: SoftScene, model: TurntableModel, theta: float, timing,
                  q_from: np.ndarray, q0: np.ndarray, entry: float
                  ) -> tuple[list[np.ndarray] | None, str]:
    """Plans the moves from q_from to checkpoint 0's configuration q0, clear of the turning task.

    The rings check the long move, the full swept volume the last few cm. Tried in
    order: one direct joint move (against the rings); then through a pre-pre-entry
    pose: the ring as at checkpoint 0 moved toward the robot, outward from the
    turntable axis, up, back along the wire, or combinations (PRE_PRE_DIRECTIONS,
    PRE_PRE_DISTANCES away), the IK solution closest to q0, outside the rings. These
    are tried in order of their last move's length; home -> it is checked against
    the rings, it -> q0 against the full swept volume.

    Args:
        kin: The robot's kinematics (ctu_crs.CRS93: fk, ik, in_limits).
        scene: The soft model of the scene (the rings are cached on it).
        model: The perceived turntable model.
        theta: Turntable angle at the start [rad] (for the self checks and the
            direction back along the wire).
        timing: The robot's timing model (execution.timing.RobotTiming).
        q_from: Where the approach starts (q_home) [rad].
        q0: The waiting pose (checkpoint 0) [rad].
        entry: Where the path starts before the open end [m].

    Returns:
        The configurations from q_from to q0 (None if nothing works) and how.
    """
    rings = getattr(scene, "_approach_rings", None)
    if rings is None:
        rings = scene._approach_rings = ApproachRings(scene)
    q_from, q0 = np.asarray(q_from, float), np.asarray(q0, float)
    ok, least = rings.move_free(q_from, q0)
    if ok and rings.self_free(q_from, q0, theta):
        return [q_from, q0], f"one direct joint move, ring gap {1000 * least:.1f} mm"
    ring = kin.fk(q0) @ ring_in_flange()
    directions = pre_pre_directions(model, rings, ring[:3, 3], theta, entry)
    # All candidates first, then the cheap checks, then the full check of the last move
    # in order of its length in joint space (a pose with a turned hoop can be far from
    # the waiting pose: its "last few cm" are then a long, slow, usually failing check).
    candidates = pre_pre_candidates(kin, rings, ring, q0, directions)
    for _, name, distance, q_pre in sorted(candidates, key=lambda c: c[0]):
        ok, least = rings.move_free(q_from, q_pre)
        if not ok or not rings.self_free(q_from, q_pre, theta):
            continue
        last = swept_clearance(scene, timing, theta, [q_pre, q0])  # the last move: the full check
        if last is not None:
            return ([q_from, q_pre, q0], f"through a pre-pre-entry pose {100 * distance:.0f}"
                    f" cm {name}: ring gap {1000 * least:.1f} mm, then {1000 * last:.1f} mm "
                    f"soft clearance into the waiting pose")
    return None, ("no direct move or pre-pre-entry pose (toward the robot / outward / up / "
                  "back, 5-15 cm) clears the task's rings")


def swept_clearance(scene: SoftScene, timing, theta: float, qs: list[np.ndarray]) -> float | None:
    """Checks the moves through qs against the scene and the swept volume.

    Args:
        scene: The soft model of the scene.
        timing: The robot's timing model.
        theta: Turntable angle [rad] (held fixed).
        qs: The configurations [rad].

    Returns:
        The least clearance [m], or None if any move hits.
    """
    checks = check_moves(scene, lambda t: theta, 0.0, timing, np.array(qs),
                         np.zeros(len(qs), int), swept=True)[0]
    return None if any(c.hits for c in checks) else min(c.clearance for c in checks)


def pre_pre_directions(model: TurntableModel, rings: ApproachRings, p: np.ndarray,
                       theta: float, entry: float) -> dict[str, np.ndarray]:
    """Lists the directions a pre-pre-entry pose may lie in from the ring centre p.

    Args:
        model: The perceived turntable model.
        rings: The task's rings (their axis).
        p: The ring centre at checkpoint 0, robot frame [m].
        theta: Turntable angle [rad].
        entry: Where the path starts before the open end [m].

    Returns:
        By name (PRE_PRE_DIRECTIONS): up, back along the wire, outward from the
        turntable axis, toward the robot, and combinations (not unit length);
        outward and toward the robot are left out when undefined.
    """
    outward = np.append(p[:2] - rings.axis, 0.0)
    outward = outward / np.linalg.norm(outward) if np.linalg.norm(outward) > 1e-6 else None
    back = -model.checkpoint_T(wire_path(0, entry), 0, theta)[:3, 2]  # against the travel
    up = np.array([0.0, 0.0, 1.0])
    directions = {"up": up, "back": back, "back and up": back + up}
    if outward is not None:
        directions.update({"outward": outward, "outward and up": outward + up})
    to_robot = np.append(-p[:2], 0.0)
    if np.linalg.norm(to_robot) > 1e-6:
        to_robot /= np.linalg.norm(to_robot)
        directions.update({"toward the robot": to_robot, "toward the robot and up": to_robot + up})
    return directions


def pre_pre_candidates(kin, rings: ApproachRings, ring: np.ndarray, q0: np.ndarray,
                       directions: dict[str, np.ndarray]) -> list[tuple]:
    """Finds the pre-pre-entry poses with a short last move and outside the rings.

    Args:
        kin: The robot's kinematics.
        rings: The task's rings.
        ring: The ring's pose at checkpoint 0 (hoop_center), robot frame.
        q0: The waiting pose [rad].
        directions: pre_pre_directions' result.

    Returns:
        [(last move [rad, largest joint change], name, distance [m], q)], in
        PRE_PRE_DIRECTIONS order and PRE_PRE_DISTANCES order.
    """
    flange_of_ring = np.linalg.inv(ring_in_flange())
    p = ring[:3, 3]
    out = []
    for name in PRE_PRE_DIRECTIONS:
        if name not in directions:
            continue
        direction = directions[name] / np.linalg.norm(directions[name])
        for distance in PRE_PRE_DISTANCES:
            q_pre = ik_ring_position(kin, ring[:3, :3], q0, flange_of_ring,
                                     p + distance * direction)
            if q_pre is None or np.abs(q_pre - q0).max() > APPROACH_LAST_MAX:
                continue
            if rings.clearance(q_pre)[0] <= APPROACH_MIN_GAP:
                continue  # not outside the rings
            out.append((float(np.abs(q_pre - q0).max()), name, distance, q_pre))
    return out


def ik_ring_position(kin, R0: np.ndarray, q0: np.ndarray, flange_of_ring: np.ndarray,
                     position: np.ndarray):
    """Finds the in-limits IK closest to q0 that puts the ring centre at position.

    The ring's orientation is free around R0: every roll in PRE_PRE_ROLLS and tilt
    in PRE_PRE_TILTS (about two horizontal axes).

    Args:
        kin: The robot's kinematics.
        R0: The waiting pose's ring orientation, robot frame.
        q0: The waiting pose [rad].
        flange_of_ring: The flange in the ring frame (inverse of ring_in_flange()).
        position: The ring centre, robot frame [m].

    Returns:
        The configuration [rad], or None if no IK solution is within the limits.
    """
    best, best_d = None, np.inf
    for ta in PRE_PRE_TILTS:
        for tb in PRE_PRE_TILTS:
            Rt = rotation_about((1.0, 0.0, 0.0), ta) @ rotation_about((0.0, 1.0, 0.0), tb)
            for roll in PRE_PRE_ROLLS:
                T = np.eye(4)
                T[:3, :3] = Rt @ R0 @ rotation_about((0.0, 0.0, 1.0), roll)
                T[:3, 3] = position
                for q in kin.ik(T @ flange_of_ring):
                    if kin.in_limits(q):
                        d = float(np.abs(q - q0).max())
                        if d < best_d:
                            best, best_d = q, d
    return best
