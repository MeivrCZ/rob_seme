"""Rigid-motion helpers: the SE(3) logarithm, exponential and geodesic interpolation.

Shared by the planner (poses interpolated along the wire) and the hoop helpers. A
twist is ``(w, v)``: the rotation vector w [rad] and the translational part v [m].
"""

from __future__ import annotations

import numpy as np


def _skew(w: np.ndarray) -> np.ndarray:
    """Return the skew-symmetric matrix [w] of w, so that w x v = [w] v."""
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def se3_log(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the twist (w, v) of a rigid transform, so that T = exp([w, v]).

    Args:
        T: A 4x4 homogeneous transform.

    Returns:
        ``(w, v)``: the rotation vector [rad] and the translational part [m].
    """
    R, p = T[:3, :3], T[:3, 3]
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = float(np.arccos(c))  # the rotation angle
    if th < 1e-9:
        return np.zeros(3), p.copy()
    if np.pi - th < 1e-6:  # half a turn: the axis from R + I
        k = int(np.argmax(np.diag(R)))
        axis = (R[:, k] + np.eye(3)[:, k]) / np.sqrt(2.0 * (1.0 + R[k, k]))
        w = th * axis
    else:
        w = th / (2.0 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0],
                                                 R[1, 0] - R[0, 1]])
    W = _skew(w)
    V_inv = np.eye(3) - 0.5 * W + (1.0 / th ** 2) * (
        1.0 - th * np.sin(th) / (2.0 * (1.0 - np.cos(th)))) * (W @ W)
    return w, V_inv @ p


def se3_exp(w: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Return the rigid transform exp([w, v]) of a twist.

    Args:
        w: The rotation vector [rad].
        v: The translational part [m].

    Returns:
        The 4x4 homogeneous transform.
    """
    th = float(np.linalg.norm(w))
    W = _skew(w)
    T = np.eye(4)
    if th < 1e-9:
        T[:3, :3] = np.eye(3) + W
        T[:3, 3] = v
        return T
    A, B = np.sin(th) / th, (1.0 - np.cos(th)) / th ** 2
    T[:3, :3] = np.eye(3) + A * W + B * (W @ W)
    T[:3, 3] = (np.eye(3) + B * W + (th - np.sin(th)) / th ** 3 * (W @ W)) @ v
    return T


def se3_interpolate(Ta: np.ndarray, Tb: np.ndarray, u: float) -> np.ndarray:
    """Return the pose a fraction u along the geodesic from Ta to Tb.

    The geodesic is Ta exp(u log(Ta^-1 Tb)): constant angular and linear velocity in
    Ta's moving frame.

    Args:
        Ta: The 4x4 start pose (u = 0).
        Tb: The 4x4 end pose (u = 1).
        u: The fraction along the geodesic [-].

    Returns:
        The interpolated 4x4 pose.
    """
    w, v = se3_log(np.linalg.inv(Ta) @ Tb)
    return Ta @ se3_exp(u * w, u * v)


def rotation_about(axis, a: float) -> np.ndarray:
    """Return the rotation matrix by angle a [rad] about a unit axis (Rodrigues' formula).

    Args:
        axis: The unit rotation axis (3 components).
        a: The angle [rad].

    Returns:
        The 3x3 rotation matrix.
    """
    c, s_ = np.cos(a), np.sin(a)
    x, y, z = axis
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s_, x * z * (1 - c) + y * s_],
                     [y * x * (1 - c) + z * s_, c + y * y * (1 - c), y * z * (1 - c) - x * s_],
                     [z * x * (1 - c) - y * s_, z * y * (1 - c) + x * s_, c + z * z * (1 - c)]])
