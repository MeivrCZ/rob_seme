"""The hoop chain (flange -> adapter -> hoop mount -> ring centre) with validated SE(3).

An earlier construction of the hoop flange targets from puzzle D's checkpoints (task
P2.2), with the ring tilted only about the checkpoint's x axis. The planner uses
common.hoop_pose instead; nothing in final/ imports this module, it is kept as the
reference implementation of the hoop chain.

Homogeneous transforms are 4x4 matrices, and composition follows T_world_A @ T_A_B
(the convention of the robotics lab homework). Every transform is validated as a
proper rigid transform (ValueError otherwise).
"""

from __future__ import annotations

import numpy as np

from common.placement import HOOP_MOUNT, MODELS, load_urdf


def se3_compose(T_left: np.ndarray, T_right: np.ndarray) -> np.ndarray:
    """Compose two homogeneous transforms: T_left @ T_right.

    Args:
        T_left: The left 4x4 transform (e.g. T_world_A).
        T_right: The right 4x4 transform (e.g. T_A_B).

    Returns:
        The composed 4x4 transform.

    Raises:
        ValueError: Either input is not a proper rigid transform.
    """
    return _validate_transform(T_left) @ _validate_transform(T_right)


def se3_inverse(T: np.ndarray) -> np.ndarray:
    """Invert a rigid transform via R^T and -R^T p (no general 4x4 inverse).

    Args:
        T: The 4x4 rigid transform.

    Returns:
        The inverse 4x4 transform.

    Raises:
        ValueError: T is not a proper rigid transform.
    """
    transform = _validate_transform(T)
    inverse = np.eye(4)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def _validate_transform(T: np.ndarray) -> np.ndarray:
    """Return T as a float 4x4 array, checked to be a proper rigid transform.

    Raises:
        ValueError: Wrong shape, non-finite values, wrong bottom row, a rotation block
            that is not orthonormal or has determinant other than +1.
    """
    transform = np.asarray(T, dtype=float)
    if transform.shape != (4, 4):
        raise ValueError("a transform must have shape (4, 4)")
    if not np.all(np.isfinite(transform)):
        raise ValueError("a transform must contain only finite values")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-10):
        raise ValueError("the bottom row of a homogeneous transform must be [0, 0, 0, 1]")
    if not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-7):
        raise ValueError("the transform rotation block must be orthonormal")
    if abs(np.linalg.det(transform[:3, :3]) - 1.0) > 1e-6:
        raise ValueError("the transform rotation block must have determinant +1")
    return transform


def so3_rx(angle: float) -> np.ndarray:
    """Return the 3x3 rotation by ``angle`` [rad] about the local x axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0],
                     [0.0, c, -s],
                     [0.0, s, c]])


def so3_rz(angle: float) -> np.ndarray:
    """Return the 3x3 rotation by ``angle`` [rad] about the local z axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0],
                     [s, c, 0.0],
                     [0.0, 0.0, 1.0]])


def checkpoint_ring_target(checkpoint_T: np.ndarray, roll: float = 0.0,
                           tilt: float = 0.0) -> np.ndarray:
    """Construct the desired ring-centre frame for one checkpoint.

    The ring frame origin is the ring centre. Its z axis is the checkpoint
    tangent, after tilt around checkpoint x. Roll is applied around that ring
    axis and cannot move the ring centre.

    Args:
        checkpoint_T: The 4x4 checkpoint frame (z = tangent), robot base frame.
        roll: Rotation of the ring about its own axis [rad].
        tilt: Rotation about the checkpoint's x axis [rad].

    Returns:
        The 4x4 ring-centre frame.

    Raises:
        ValueError: An invalid checkpoint transform or a non-finite roll or tilt.
    """
    checkpoint = _validate_transform(checkpoint_T)
    if not np.isfinite(roll) or not np.isfinite(tilt):
        raise ValueError("roll and tilt must be finite")

    ring = np.eye(4)
    ring[:3, :3] = checkpoint[:3, :3] @ so3_rx(tilt) @ so3_rz(roll)
    ring[:3, 3] = checkpoint[:3, 3]
    return ring


def _fixed_mount_frames() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the fixed frames of the hoop chain from the URDFs.

    Returns:
        ``(flange_to_adapter, hoop_mount, hoop_link_to_ring)``, 4x4 transforms each.
    """
    robot = load_urdf(MODELS / "crs93.urdf")
    hoop = load_urdf(MODELS / "hoop.urdf")
    flange_to_adapter = robot.get_transform("adapter_front", "flange")
    hoop_link_to_ring = hoop.get_transform("hoop_center", hoop.base_link)
    hoop_mount = np.asarray(HOOP_MOUNT, dtype=float)
    return (_validate_transform(flange_to_adapter),
            _validate_transform(hoop_mount),
            _validate_transform(hoop_link_to_ring))


def hoop_mount_target(checkpoint_T: np.ndarray, roll: float = 0.0,
                      tilt: float = 0.0) -> np.ndarray:
    """Construct the adapter-front pose that puts the ring centre on a checkpoint.

    Args:
        checkpoint_T: The 4x4 checkpoint frame, robot base frame.
        roll: Rotation of the ring about its own axis [rad].
        tilt: Rotation about the checkpoint's x axis [rad].

    Returns:
        The 4x4 adapter-front pose in the robot base frame.
    """
    ring_target = checkpoint_ring_target(checkpoint_T, roll=roll, tilt=tilt)
    _, hoop_mount, hoop_link_to_ring = _fixed_mount_frames()
    adapter_to_ring = se3_compose(hoop_mount, hoop_link_to_ring)
    return se3_compose(ring_target, se3_inverse(adapter_to_ring))


def flange_target(checkpoint_T: np.ndarray, roll: float = 0.0,
                  tilt: float = 0.0) -> np.ndarray:
    """Construct the flange pose whose mounted hoop reaches a checkpoint.

    Args:
        checkpoint_T: The 4x4 checkpoint frame, robot base frame.
        roll: Rotation of the ring about its own axis [rad].
        tilt: Rotation about the checkpoint's x axis [rad].

    Returns:
        A 4x4 flange transform in the robot base frame, which can be passed directly
        to ctu_crs.CRS93.ik.
    """
    adapter_target = hoop_mount_target(checkpoint_T, roll=roll, tilt=tilt)
    flange_to_adapter, _, _ = _fixed_mount_frames()
    return se3_compose(adapter_target, se3_inverse(flange_to_adapter))


def hoop_ring_pose_from_flange(flange_T: np.ndarray) -> np.ndarray:
    """Return the mounted hoop's ring-centre frame for a flange pose.

    Args:
        flange_T: The 4x4 flange pose, robot base frame.

    Returns:
        The 4x4 ring-centre frame, robot base frame.
    """
    flange = _validate_transform(flange_T)
    flange_to_adapter, hoop_mount, hoop_link_to_ring = _fixed_mount_frames()
    adapter = se3_compose(flange, flange_to_adapter)
    return se3_compose(se3_compose(adapter, hoop_mount), hoop_link_to_ring)
