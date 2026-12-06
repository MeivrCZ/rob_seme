"""IK helpers for CRS93 flange poses, shared by planning and execution.

The analytical IK is provided by ``ctu_crs.CRS93.ik``. This module expands
wrist-angle wraps within the robot's joint limits, refines solutions near the
wrist singularity when a previous configuration is available (damped least
squares on a finite-difference Jacobian), and selects a continuous solution
along a target sequence. Pose errors are 6-vectors: translation [m], then the
rotation vector [rad].
"""

from __future__ import annotations

from itertools import product
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

WRIST_JOINTS = (3, 4, 5)  # indices of q4, q5, q6 (the wrist), whose angles may wrap by 2 pi
TWO_PI = 2.0 * np.pi
# rad, |q5| below this counts as near the wrist singularity, where the analytical
# IK fixes q4 = 0 and the numerical refinement is tried as well.
SINGULARITY_TOL = np.deg2rad(3.0)


class CRS93Kinematics(Protocol):
    """The kinematic interface used by these IK helpers."""

    q_min: ArrayLike
    q_max: ArrayLike

    def ik(self, pose: np.ndarray) -> list[np.ndarray]:
        """Return the configurations [rad] reaching a flange pose (analytical IK)."""
        ...

    def fk(self, q: ArrayLike) -> np.ndarray:
        """Return the flange pose (4x4) of a configuration q [rad]."""
        ...

    def in_limits(self, q: ArrayLike) -> bool:
        """Return whether a configuration q [rad] lies within the joint limits."""
        ...


def _validate_pose(pose: ArrayLike) -> np.ndarray:
    """Return a pose as a finite 4x4 float array (ValueError otherwise)."""
    T = np.asarray(pose, dtype=float)
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise ValueError("pose must be a finite 4x4 homogeneous transform")
    return T


def _validate_configuration(q: ArrayLike, name: str) -> np.ndarray:
    """Return a configuration as a finite 1D float array (ValueError naming ``name`` otherwise)."""
    configuration = np.asarray(q, dtype=float)
    if configuration.ndim != 1 or not np.all(np.isfinite(configuration)):
        raise ValueError(f"{name} must be a finite one-dimensional configuration")
    return configuration


def _skew_part(R: np.ndarray) -> np.ndarray:
    """Return the vector of R - R^T: (R32 - R23, R13 - R31, R21 - R12)."""
    return np.array([R[2, 1] - R[1, 2],
                     R[0, 2] - R[2, 0],
                     R[1, 0] - R[0, 1]])


def _axis_near_pi(R: np.ndarray, angle: float) -> np.ndarray:
    """Return the rotation vector of a rotation by (nearly) pi, from the diagonal of R.

    Args:
        R: The 3x3 rotation matrix.
        angle: Its rotation angle [rad] (close to pi).
    """
    axis = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0.0))
    index = int(np.argmax(axis))
    for other in range(3):
        if other != index:
            axis[other] *= np.sign(R[index, other] + R[other, index])
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        axis[index] = 1.0
        norm = 1.0
    return angle * axis / norm


def so3_log(R: np.ndarray) -> np.ndarray:
    """Return the rotation vector [rad] of a 3x3 rotation matrix R."""
    cosine = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cosine)
    if angle < 1e-9:
        return _skew_part(R) / 2.0
    if np.pi - angle < 1e-6:
        return _axis_near_pi(R, angle)
    return angle * _skew_part(R) / (2.0 * np.sin(angle))


def pose_error(current: np.ndarray, desired: np.ndarray) -> np.ndarray:
    """Return the six-dimensional pose error from ``current`` to ``desired``.

    Args:
        current: The current 4x4 pose.
        desired: The desired 4x4 pose.

    Returns:
        Shape (6,): the translation difference [m], then the rotation vector of
        desired R @ current R^T [rad] (in the base frame).
    """
    return np.concatenate((
        desired[:3, 3] - current[:3, 3],
        so3_log(desired[:3, :3] @ current[:3, :3].T),
    ))


def jacobian_finite_forward_differences(
    robot: CRS93Kinematics,
    q: ArrayLike,
    delta: float = 1e-6,
) -> np.ndarray:
    """Compute the CRS93 flange Jacobian with finite forward differences.

    Each joint is perturbed only in the positive direction, using
    (fk(q + delta e_i) - fk(q)) / delta (the difference as a pose_error). This form
    is used by numerical IK.

    Args:
        robot: The kinematics (fk).
        q: The configuration [rad].
        delta: The joint perturbation [rad].

    Returns:
        The 6 x n Jacobian: rows translation [m/rad], then rotation [rad/rad].

    Raises:
        ValueError: q is not a finite 1D configuration or delta is not positive.
    """
    configuration = _validate_configuration(q, "q")
    if delta <= 0.0:
        raise ValueError("delta must be positive")

    current = robot.fk(configuration)
    jacobian = np.zeros((6, configuration.size))
    for joint in range(configuration.size):
        perturbed = configuration.copy()
        perturbed[joint] += delta
        jacobian[:, joint] = pose_error(current, robot.fk(perturbed)) / delta
    return jacobian


def ik_numerical(
    robot: CRS93Kinematics,
    target: ArrayLike,
    q_init: ArrayLike,
    max_iterations: int = 100,
    acceptable_err: float = 1e-7,
    damping: float = 1e-4,
) -> tuple[np.ndarray, bool]:
    """Refine a nearby IK solution by damped least squares and line search.

    Args:
        robot: The kinematics (fk).
        target: The desired 4x4 flange pose.
        q_init: The seed configuration [rad].
        max_iterations: The most damped least-squares steps.
        acceptable_err: The pose error norm counted as converged (m and rad mixed).
        damping: The damping added to J J^T.

    Returns:
        ``(q, converged)``: the last configuration [rad] and whether its pose error
        is within ``acceptable_err``; it stops early (not converged) when no step
        length reduces the error.

    Raises:
        ValueError: An invalid target, seed, iteration count, tolerance or damping.
    """
    desired = _validate_pose(target)
    q = _validate_configuration(q_init, "q_init").copy()
    if max_iterations < 1 or acceptable_err <= 0.0 or damping < 0.0:
        raise ValueError("iteration count, tolerance, or damping is invalid")

    for _ in range(max_iterations):
        current = robot.fk(q)
        error = pose_error(current, desired)
        if np.linalg.norm(error) <= acceptable_err:
            return q, True

        step = _damped_step(robot, q, error, damping)
        improved = _line_search(robot, q, step, desired, np.linalg.norm(error))
        if improved is None:
            return q, False
        q = improved

    return q, bool(np.linalg.norm(pose_error(robot.fk(q), desired)) <= acceptable_err)


def _damped_step(robot: CRS93Kinematics, q: np.ndarray, error: np.ndarray,
                 damping: float) -> np.ndarray:
    """Return the damped least-squares joint step J^T (J J^T + damping I)^-1 error."""
    jacobian = jacobian_finite_forward_differences(robot, q)
    return jacobian.T @ np.linalg.solve(
        jacobian @ jacobian.T + damping * np.eye(6), error
    )


def _line_search(robot: CRS93Kinematics, q: np.ndarray, step: np.ndarray,
                 desired: np.ndarray, old_error: float) -> np.ndarray | None:
    """Return the first of q + step, q + step / 2, ... with a smaller pose error.

    The step scale halves down to 1e-6; None if no scale improves on ``old_error``.
    """
    scale = 1.0
    while scale >= 1e-6:
        candidate = q + scale * step
        candidate_error = np.linalg.norm(pose_error(robot.fk(candidate), desired))
        if candidate_error < old_error:
            return candidate
        scale *= 0.5
    return None


def _wrist_variants(
    robot: CRS93Kinematics,
    q: ArrayLike,
) -> list[np.ndarray]:
    """Return all +/-2 pi wrist variants of q lying within the joint limits.

    Raises:
        ValueError: The shapes of q and the joint limits do not match.
    """
    solution = np.asarray(q, dtype=float)
    q_min = np.asarray(robot.q_min, dtype=float)
    q_max = np.asarray(robot.q_max, dtype=float)
    if solution.shape != q_min.shape or q_min.shape != q_max.shape:
        raise ValueError("IK result and robot joint-limit shapes do not match")

    offsets: list[range] = []
    for joint in WRIST_JOINTS:
        first = int(np.ceil((q_min[joint] - solution[joint]) / TWO_PI))
        last = int(np.floor((q_max[joint] - solution[joint]) / TWO_PI))
        offsets.append(range(first, last + 1))

    variants = []
    for wraps in product(*offsets):
        candidate = solution.copy()
        candidate[list(WRIST_JOINTS)] += TWO_PI * np.asarray(wraps)
        if robot.in_limits(candidate):
            variants.append(candidate)
    return variants


def _append_unique(solutions: list[np.ndarray], candidate: np.ndarray) -> None:
    """Append a configuration unless an equal one (1e-8) is already there."""
    if not any(np.allclose(candidate, existing, atol=1e-8, rtol=0.0)
               for existing in solutions):
        solutions.append(candidate)


def _matches_pose(robot: CRS93Kinematics, q: np.ndarray, target: np.ndarray) -> bool:
    """Return whether fk(q) equals the target within 1e-6 (m and rad)."""
    error = pose_error(robot.fk(q), target)
    return bool(np.linalg.norm(error[:3]) <= 1e-6
                and np.linalg.norm(error[3:]) <= 1e-6)


def all_solutions(
    robot: CRS93Kinematics,
    target: ArrayLike,
    q_previous: ArrayLike | None = None,
    singularity_tol: float = SINGULARITY_TOL,
) -> list[np.ndarray]:
    """Return valid analytical solutions and wrist-wrap variants.

    Near q5 = 0, the analytical solver fixes q4 to zero because the wrist
    orientation does not uniquely determine q4 and q6. When ``q_previous`` is
    supplied, numerical IK is additionally seeded with each analytical
    position branch and the previous wrist configuration to preserve a
    continuous branch through the singularity.

    Args:
        robot: The kinematics (ik, fk, in_limits, q_min, q_max).
        target: The desired 4x4 flange pose.
        q_previous: The previous configuration [rad], or None.
        singularity_tol: |q5| [rad] below which the numerical refinement runs.

    Returns:
        The distinct solutions [rad], sorted lexicographically.

    Raises:
        ValueError: An invalid target, q_previous, tolerance or IK result shape.
    """
    desired = _validate_pose(target)
    if singularity_tol < 0.0:
        raise ValueError("singularity_tol must be non-negative")
    previous = _validate_previous(robot, q_previous)

    raw_solutions = robot.ik(desired)
    solutions: list[np.ndarray] = []
    for raw in raw_solutions:
        candidate = np.asarray(raw, dtype=float)
        if candidate.shape != np.asarray(robot.q_min).shape:
            raise ValueError("robot.ik returned a configuration with an invalid shape")

        if abs(candidate[4]) <= singularity_tol:
            refined, converged = _refine_near_singularity(robot, desired, candidate, previous)
            if converged:
                _append_wrist_variants(robot, solutions, refined)

        if _matches_pose(robot, candidate, desired):
            _append_wrist_variants(robot, solutions, candidate)

    return sorted(solutions, key=lambda q: tuple(float(v) for v in q))


def _validate_previous(robot: CRS93Kinematics, q_previous: ArrayLike | None
                       ) -> np.ndarray | None:
    """Return the previous configuration as a float array (None stays None); ValueError if invalid."""
    if q_previous is None:
        return None
    previous = np.asarray(q_previous, dtype=float)
    if previous.shape != np.asarray(robot.q_min).shape or not np.all(
        np.isfinite(previous)
    ):
        raise ValueError("q_previous must be a finite robot configuration")
    return previous


def _refine_near_singularity(robot: CRS93Kinematics, desired: np.ndarray,
                             candidate: np.ndarray, previous: np.ndarray | None
                             ) -> tuple[np.ndarray, bool]:
    """Run numerical IK seeded with an analytical branch and the previous wrist joints.

    Returns:
        ``(q, converged)`` as from ik_numerical.
    """
    seed = candidate.copy()
    if previous is not None:
        seed[list(WRIST_JOINTS)] = previous[list(WRIST_JOINTS)]
    return ik_numerical(robot, desired, seed)


def _append_wrist_variants(robot: CRS93Kinematics, solutions: list[np.ndarray],
                           q: np.ndarray) -> None:
    """Append the in-limit wrist-wrap variants of q not yet in solutions."""
    for variant in _wrist_variants(robot, q):
        _append_unique(solutions, variant)


def select_continuous_branch(
    solutions: list[np.ndarray],
    q_previous: ArrayLike,
) -> np.ndarray | None:
    """Choose the valid solution nearest the previous configuration.

    Wrist wraps must be expanded with ``all_solutions`` first; minimizing
    ordinary joint-space distance then follows the nearest equivalent branch.

    Args:
        solutions: The candidate configurations [rad].
        q_previous: The previous configuration [rad].

    Returns:
        A copy of the nearest solution (Euclidean joint distance), or None if there
        are no IK solutions.

    Raises:
        ValueError: A solution has the wrong shape or is not finite.
    """
    previous = _validate_configuration(q_previous, "q_previous")
    if not solutions:
        return None

    candidates = [np.asarray(q, dtype=float) for q in solutions]
    if any(q.shape != previous.shape or not np.all(np.isfinite(q))
           for q in candidates):
        raise ValueError("all solutions must match q_previous and be finite")
    return min(candidates, key=lambda q: float(np.linalg.norm(q - previous))).copy()


def continue_ik(
    robot: CRS93Kinematics,
    target: ArrayLike,
    q_previous: ArrayLike,
    singularity_tol: float = SINGULARITY_TOL,
) -> np.ndarray | None:
    """Solve a target and return the solution continuing the previous branch.

    Args:
        robot: The kinematics.
        target: The desired 4x4 flange pose.
        q_previous: The previous configuration [rad].
        singularity_tol: |q5| [rad] below which the numerical refinement runs.

    Returns:
        The solution nearest q_previous [rad], or None if there is none.
    """
    solutions = all_solutions(
        robot, target, q_previous=q_previous, singularity_tol=singularity_tol
    )
    return select_continuous_branch(solutions, q_previous)
