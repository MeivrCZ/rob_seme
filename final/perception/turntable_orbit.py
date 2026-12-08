"""Phase 1 (perception): estimate the turntable's orbit from timestamped ArUco images.

`capture_series` grabs the timed image series, `measure_base` turns one image into a
`BaseMeasurement` (the base's centre in robot XY at marker height and its yaw), and
`fit_orbit` fits the turntable model to the series: a constant angular speed from the
unwrapped yaws (robust, iteratively reweighted least squares), then the axis and the
base's offset from it as a circle through the positions, using complex numbers for XY
(a rotation about the axis is a multiplication by a unit complex exponential).
`draw_orbit` overlays the result on a camera frame for the logs.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from perception.aruco_block_detector import ArucoBlockDetector, BlockPose
from perception.homography import Homography
from common.contracts import CAMERA_DELAY, BaseMeasurement, TurntableModel
from common.fitted import base_shift

MARKER_HEIGHT_ABOVE_TABLE_M = 0.0646  # [m] height of the base's ArUco marker plane above the table
MIN_SAMPLES = 4  # the fewest measurements (and images) the orbit fit accepts


@dataclass(frozen=True)
class OrbitFit:
    """The fitted turntable model and its residual errors.

    Attributes:
        model: The turntable model (zero phase at the last exposure).
        xy_rmse_m: RMS of the base position residuals in the robot frame [m].
        yaw_rmse_rad: RMS of the base yaw residuals [rad].
    """

    model: TurntableModel
    xy_rmse_m: float
    yaw_rmse_rad: float

    @property
    def radius_m(self) -> float:
        """Distance of the base centre from the turntable axis [m]."""
        return float(np.linalg.norm(self.model.base_offset))

    @property
    def signed_omega(self) -> float:
        """Angular speed with the sign of the direction [rad/s]."""
        return self.model.direction * self.model.omega

    @property
    def period_s(self) -> float:
        """Time of one revolution [s]."""
        return float(2 * np.pi / self.model.omega)


def capture_series(
    grab_image: Callable[[], np.ndarray],
    count: int = 10,
    interval_s: float = 1.0,
    camera_delay_s: float = CAMERA_DELAY,
) -> Iterator[tuple[float, np.ndarray]]:
    """Warm up the camera, then yield frames with their monotonic exposure times.

    The frames are grabbed on a fixed schedule (@interval_s apart from the first);
    the exposure time is the grab's return time minus the camera delay.

    Args:
        grab_image: Returns one camera image.
        count: Number of frames.
        interval_s: Time between the frames [s].
        camera_delay_s: Delay from the exposure to the image's arrival [s].

    Yields:
        (exposure time on `time.monotonic` [s], image).

    Raises:
        ValueError: @count below MIN_SAMPLES, or a non-positive / non-finite interval,
            or a negative / non-finite delay.
    """
    if count < MIN_SAMPLES:
        raise ValueError(f"Measuring the orbit needs at least {MIN_SAMPLES} images.")
    if not np.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("The interval between the images must be positive and finite.")
    if not np.isfinite(camera_delay_s) or camera_delay_s < 0:
        raise ValueError("The camera delay must be finite and non-negative.")

    grab_image()  # The first image takes longer to acquire.
    start = time.monotonic()
    for index in range(count):
        time.sleep(max(0.0, start + index * interval_s - time.monotonic()))
        frame = grab_image()
        yield time.monotonic() - camera_delay_s, frame


def measure_base(image: np.ndarray, t_capture: float, detector: ArucoBlockDetector,
                 homography: Homography, marker_z: float) -> BaseMeasurement | None:
    """Detect the ArUco markers in an image and measure the base in robot XY.

    Args:
        image: The camera image.
        t_capture: Its exposure time [s].
        detector: The ArUco detector.
        homography: The camera calibration.
        marker_z: Height of the marker plane in the robot frame [m].

    Returns:
        The measurement, or None when no marker was detected.
    """
    pose = detector.detect(image)
    if pose is None:
        return None
    return measure_base_pose(pose, t_capture, homography, marker_z)


def measure_base_pose(pose: BlockPose, t_capture: float, homography: Homography,
                      marker_z: float) -> BaseMeasurement:
    """Map a detected base centre and the direction of its x axis to robot XY.

    With both markers the centre is the mean of their corners mapped to the marker
    plane; with one, the detector's image-space centre estimate is mapped.

    Args:
        pose: The detection.
        t_capture: Its exposure time [s].
        homography: The camera calibration.
        marker_z: Height of the marker plane in the robot frame [m].

    Returns:
        The base's centre [m] and yaw [rad] in the robot frame.
    """
    markers = np.array([
        [homography.pixel_to_robot(float(u), float(v), marker_z) for u, v in corners]
        for corners in pose.corners_by_id.values()
    ])
    if len(markers) == 2:
        xy = markers.mean(axis=(0, 1))
    else:
        xy = np.array(homography.pixel_to_robot(*pose.center_px, marker_z))
    # ArUco corners are ordered in the marker frame. Transform the edges before
    # measuring yaw so a tilted camera does not skew the angle.
    direction = (markers[:, 1] - markers[:, 0] + markers[:, 2] - markers[:, 3]).mean(axis=0)
    yaw = float(np.arctan2(direction[1], direction[0]))
    xy = xy + np.array(base_shift())  # the lab-fitted bias (--fitted), else 0
    return BaseMeasurement(t_capture, xy, yaw, len(markers))


def _robust_fit(design: np.ndarray, values: np.ndarray, weights: np.ndarray,
                noise_floor: float) -> np.ndarray:
    """Solve a weighted least-squares problem robustly (5 Huber-like reweightings).

    Args:
        design: Design matrix (N, k), real or complex.
        values: Observations (N,).
        weights: Prior weights of the observations (N,).
        noise_floor: Lower bound of the residual scale (same units as @values).

    Returns:
        The coefficients (k,).
    """
    weights_sqrt = np.sqrt(weights)
    for _ in range(5):
        result = np.linalg.lstsq(design * weights_sqrt[:, None], values * weights_sqrt,
                                rcond=None)[0]
        residuals = np.abs(values - design @ result)
        scale = max(noise_floor, 1.4826 * np.median(residuals))
        weights_sqrt = np.sqrt(weights * np.minimum(1.0, 2.5 * scale / np.maximum(scale, residuals)))
    return result


@dataclass(frozen=True)
class _OrbitSamples:
    """Measurements sorted by time, as arrays.

    Attributes:
        t_ref: The last exposure time [s].
        dt: Exposure times relative to @t_ref (all <= 0) [s].
        xy: Base positions (N, 2) [m].
        yaw: Base yaws (N,) [rad].
        weights: 1 for two-marker detections, 0.25 for one marker.
    """

    t_ref: float
    dt: np.ndarray
    xy: np.ndarray
    yaw: np.ndarray
    weights: np.ndarray


def _orbit_samples(measurements: Sequence[BaseMeasurement]) -> _OrbitSamples:
    """Sort and validate the measurements; weigh one-marker detections less."""
    ordered = sorted(measurements, key=lambda sample: sample.t_capture)
    t_ref = ordered[-1].t_capture
    dt = np.array([sample.t_capture - t_ref for sample in ordered])
    xy = np.array([sample.xy for sample in ordered])
    yaw = np.array([sample.yaw for sample in ordered])
    if (xy.shape != (len(dt), 2) or not np.isfinite(xy).all()
            or not np.isfinite(yaw).all() or not np.isfinite(dt).all()
            or np.any(np.diff(dt) <= 0)):
        raise ValueError("The measurements need finite coordinates and distinct capture times.")
    weights = np.array([1.0 if sample.n_markers == 2 else 0.25 for sample in ordered])
    return _OrbitSamples(t_ref, dt, xy, yaw, weights)


def _fit_yaw(dt: np.ndarray, yaw: np.ndarray, weights: np.ndarray):
    """Unwrap the yaw observations and fit yaw(dt) = yaw_ref + omega * dt.

    Args:
        dt: Exposure times relative to the last one [s].
        yaw: Measured yaws [rad].
        weights: Weights of the measurements.

    Returns:
        (yaw_ref [rad], signed omega [rad/s]).
    """
    # A provisional rate aligns the yaw observations before removing angular
    # wrapping. The median is insensitive to an isolated bad observation.
    yaw_steps = np.angle(np.exp(1j * np.diff(yaw)))
    rate = np.median(yaw_steps / np.diff(dt))
    residual_phase = np.exp(1j * (yaw - rate * dt))
    anchor = np.angle(weights @ residual_phase)
    yaw_continuous = anchor + np.angle(residual_phase * np.exp(-1j * anchor)) + rate * dt
    yaw_design = np.column_stack((np.ones(len(dt)), dt))
    yaw_ref, omega = _robust_fit(yaw_design, yaw_continuous, weights, np.deg2rad(0.15))
    return yaw_ref, omega


def _fit_circle(dt: np.ndarray, positions: np.ndarray, weights: np.ndarray, omega):
    """Fit the axis and the base offset of the orbit, both as complex XY.

    A base too close to the axis to resolve its offset gets offset 0.

    Args:
        dt: Exposure times relative to the last one [s].
        positions: Measured base positions as complex numbers x + iy [m].
        weights: Weights of the measurements.
        omega: Signed angular speed [rad/s].

    Returns:
        (design matrix, axis [m], offset at dt = 0 [m]).
    """
    # Complex numbers represent XY pairs. A unit complex exponential rotates
    # the fitted offset about the fixed axis in the plane of the turntable.
    design = np.column_stack((np.ones(len(dt)), np.exp(1j * omega * dt)))
    axis, offset = _robust_fit(design, positions, weights, 0.0002)
    residuals = np.abs(positions - design @ [axis, offset])
    if abs(offset) <= max(0.0005, 2.5 * np.median(residuals)):
        # With a centered base, its yaw is observable even when the orbit is
        # smaller than the uncertainty of the measured XY positions.
        axis = _robust_fit(design[:, :1], positions, weights, 0.0002)[0]
        offset = 0j
    return design, axis, offset


def fit_orbit(measurements: Sequence[BaseMeasurement]) -> OrbitFit:
    """Fit a constant angular speed and a circle through the timed base positions.

    The motion is resolved when consecutive samples differ by less than half a
    revolution. The last exposure defines zero phase of the returned model.

    Args:
        measurements: The base measurements (any order).

    Returns:
        The model and its residuals.

    Raises:
        ValueError: Fewer than MIN_SAMPLES measurements, invalid measurements, or a
            turntable that turned by less than 20 deg over the series.
    """
    if len(measurements) < MIN_SAMPLES:
        raise ValueError(f"Estimating the orbit needs at least {MIN_SAMPLES} detections.")

    samples = _orbit_samples(measurements)
    dt, yaw = samples.dt, samples.yaw
    yaw_ref, omega = _fit_yaw(dt, yaw, samples.weights)
    if abs(omega * dt[0]) < np.deg2rad(20):
        raise ValueError("The turntable turned by less than 20 deg. Switch Spin on or "
                         "measure for longer.")

    positions = samples.xy[:, 0] + 1j * samples.xy[:, 1]
    design, axis, offset = _fit_circle(dt, positions, samples.weights, omega)

    model = TurntableModel(
        axis_xy=np.array([axis.real, axis.imag]),
        base_offset=np.array([offset.real, offset.imag]),
        base_yaw=float(np.angle(np.exp(1j * yaw_ref))),
        direction=1 if omega > 0 else -1,
        omega=float(abs(omega)),
        theta_ref=0.0,
        t_ref=samples.t_ref,
    )
    xy_error = np.abs(positions - design @ [axis, offset])
    yaw_error = np.angle(np.exp(1j * (yaw - (yaw_ref + omega * dt))))
    return OrbitFit(model, float(np.sqrt(np.mean(xy_error ** 2))),
                    float(np.sqrt(np.mean(yaw_error ** 2))))


def draw_orbit(image: np.ndarray, fit: OrbitFit, measurements: Sequence[BaseMeasurement],
               homography: Homography, marker_z: float) -> np.ndarray:
    """Overlay the fitted circle, the measured centres and the axis on a camera frame.

    Args:
        image: The camera frame (BGR).
        fit: The orbit fit.
        measurements: The measurements behind it.
        homography: The camera calibration.
        marker_z: Height of the marker plane in the robot frame [m].

    Returns:
        A copy of the frame with the overlay.
    """
    def project(xy: np.ndarray) -> tuple[int, int]:
        """Robot XY at marker height -> rounded image pixel."""
        u, v = homography.robot_to_pixel(*xy, marker_z)
        return round(u), round(v)

    overlay = image.copy()
    model = fit.model
    axis = project(model.axis_xy)
    curve = np.array([
        project(model.axis_xy + fit.radius_m * np.array([np.cos(theta), np.sin(theta)]))
        for theta in np.linspace(0.0, 2 * np.pi, 180, endpoint=False)
    ], dtype=np.int32)
    cv2.polylines(overlay, [curve], True, (25, 25, 25), 7, cv2.LINE_AA)
    cv2.polylines(overlay, [curve], True, (235, 210, 25), 4, cv2.LINE_AA)
    for sample in measurements:
        point = project(sample.xy)
        cv2.circle(overlay, point, 8, (25, 25, 25), -1, cv2.LINE_AA)
        cv2.circle(overlay, point, 5, (0, 165, 255), -1, cv2.LINE_AA)
    cv2.drawMarker(overlay, axis, (25, 25, 25), cv2.MARKER_CROSS, 33, 7, cv2.LINE_AA)
    cv2.drawMarker(overlay, axis, (220, 40, 255), cv2.MARKER_CROSS, 33, 4, cv2.LINE_AA)

    direction = "CCW" if model.direction > 0 else "CW"
    lines = (
        f"Orbit: R={1000 * fit.radius_m:.1f} mm    {direction}    {fit.period_s:.2f} s/rev",
        "Cyan: fitted orbit    Orange: observed centers    Magenta: fitted axis",
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    width = max(cv2.getTextSize(line, font, 0.83, 2)[0][0] for line in lines)
    cv2.rectangle(overlay, (16, 18), (48 + width, 110), (35, 35, 35), -1)
    for row, line in enumerate(lines):
        origin = (32, 50 + 44 * row)
        cv2.putText(overlay, line, origin, font, 0.83, (255, 255, 255), 2, cv2.LINE_AA)
    return overlay
