"""Localise the ArUco base in one frame, predicting it with the turntable model when unseen.

Used in phase 3 by the camera phase tracker (`perception.camera_phase_tracker`) and by
the lab checks: a detection is mapped to robot XY and yaw like in phase 1
(`perception.turntable_orbit.measure_base_pose`); without one, the newest detection
is rotated about the turntable's axis to the frame's time.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from perception.aruco_block_detector import ArucoBlockDetector, BlockPose
from common.contracts import BaseMeasurement, TurntableModel, rot_z
from perception.turntable_orbit import MARKER_HEIGHT_ABOVE_TABLE_M, measure_base_pose

if TYPE_CHECKING:
    from perception.homography import Homography


@dataclass(frozen=True)
class TimedFrame:
    """One camera image with its exposure time.

    Attributes:
        image: The camera image.
        t_capture: Exposure time on `time.monotonic` [s].
    """

    image: np.ndarray
    t_capture: float


@dataclass(frozen=True)
class ArucoResult:
    """The base's position and yaw in the robot frame at one time.

    Attributes:
        t_capture: The time of the result [s].
        xy: The base's centre in robot XY [m].
        yaw: The base's yaw [rad].
        pose: The detected image-space markers; None for a prediction.
        t_last_valid: Exposure time of the detection behind this result [s].
    """

    t_capture: float
    xy: np.ndarray
    yaw: float
    pose: BlockPose | None
    t_last_valid: float


class AdvancedArucoFinder:
    """Measure the base from ArUco markers; predict it with the turntable model when unseen.

    Attributes:
        detector: The ArUco detector.
        homography: The camera calibration.
        turntable: The turntable model for predictions (None: no predictions).
    """

    def __init__(self, detector: ArucoBlockDetector, homography: Homography,
                 turntable: TurntableModel | None = None, *,
                 last_measurement: BaseMeasurement | None = None) -> None:
        """Store the detector, the calibration, the turntable model and the last measurement.

        Args:
            detector: The ArUco detector.
            homography: The camera calibration.
            turntable: The turntable model; None disables predictions.
            last_measurement: A measurement to predict from before the first detection
                (copied).
        """
        self.detector = detector
        self.homography = homography
        self.turntable = turntable
        self._last_measurement = (
            replace(last_measurement, xy=last_measurement.xy.copy())
            if last_measurement is not None else None
        )

    def advAruco(self, frame: TimedFrame) -> ArucoResult | None:
        """Measure the base in a frame, or propagate the latest detection to its time.

        Args:
            frame: The image with its exposure time.

        Returns:
            The measurement (with `pose`) or the prediction (`pose` None); None when the
            markers are not seen and nothing can be predicted.

        Raises:
            ValueError: The frame's time is not finite.
        """
        timestamp = frame.t_capture
        if not np.isfinite(timestamp):
            raise ValueError("The frame's time must be finite.")

        pose = self.detector.detect(frame.image)
        if pose is not None:
            return self._measure(pose, timestamp)
        return self._predict(timestamp)

    def _measure(self, pose: BlockPose, timestamp: float) -> ArucoResult:
        """Map a detected pose to robot XY and yaw; keep it if it is the newest one.

        Args:
            pose: The detection.
            timestamp: Its exposure time [s].

        Returns:
            The measured result.
        """
        last = self._last_measurement
        marker_z = self.homography.table_z_m + MARKER_HEIGHT_ABOVE_TABLE_M
        sample = measure_base_pose(pose, timestamp, self.homography, marker_z)
        if last is None or timestamp >= last.t_capture:
            self._last_measurement = sample
        return ArucoResult(timestamp, sample.xy.copy(), sample.yaw, pose, timestamp)

    def _predict(self, timestamp: float) -> ArucoResult | None:
        """Rotate the last measurement with the turntable to @timestamp [s].

        Returns:
            The prediction, or None without a measurement or a model, or for a time
            before the last measurement.
        """
        last = self._last_measurement
        if last is None or self.turntable is None or timestamp < last.t_capture:
            return None

        elapsed = timestamp - last.t_capture
        delta = self.turntable.direction * self.turntable.omega * elapsed
        axis = self.turntable.axis_xy
        xy = axis + rot_z(delta)[:2, :2] @ (last.xy - axis)
        yaw = (last.yaw + delta + np.pi) % (2 * np.pi) - np.pi
        return ArucoResult(timestamp, xy, float(yaw), None, last.t_capture)
