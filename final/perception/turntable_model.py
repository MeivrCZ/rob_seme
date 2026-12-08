"""Phase 1 (perception): images of the spinning puzzle -> base measurements -> turntable model.

The robot's camera takes a timed series of images over (most of) a turn of the
turntable. In every image the ArUco markers on the base are detected
(`perception.aruco_block_detector`) and mapped to the robot's XY plane at marker height
with the camera calibration (`perception.homography`), giving a `BaseMeasurement`
(position, yaw, exposure time). `perception.turntable_orbit.fit_orbit` then fits a
constant angular speed and a circle through them: the `TurntableModel` that phase 2
plans with.

Also the camera calibration's helpers: its error in the table plane (which feeds the
planning margins) and the simulator's exact calibration.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from common.cell import TABLE_Z, WORK_AREA_XY
from common.contracts import BaseMeasurement, PerceptionResult
from common.runlog import Log, PhaseFailed, deg, mm
from perception.aruco_block_detector import ArucoBlockDetector
from perception.homography import Homography
from perception.turntable_orbit import (MARKER_HEIGHT_ABOVE_TABLE_M, OrbitFit, capture_series,
                                        draw_orbit, fit_orbit, measure_base)

MIN_DETECTIONS = 8  # images with the markers needed (the orbit fit itself needs 4)


def calibration_sd(calibration: Homography) -> float:
    """Return the calibration's error in the table plane.

    Args:
        calibration: The fitted camera calibration.

    Returns:
        The XY reconstruction RMS on the held-out points (`Homography.validate`) [m];
        0 when there are no held-out points (e.g. the simulator's exact calibration).
    """
    try:
        check = calibration.validate()
    except Exception:  # noqa: BLE001 - no held-out points / no samples
        return 0.0
    if not check.get("count") or "holdout" not in str(check.get("subset", "")):
        return 0.0
    return 1e-3 * float(check["xy_rmse_mm"])


def simulated_calibration() -> Homography:
    """Fit the 3x4 camera matrix to the simulator's camera model (`simulation.camera.Camera`).

    The simulator's stand-in for the calibration from hoop images: the "calibration"
    of a perfect camera, from exact projections of a 4x4 grid on three levels over the
    work area, without held-out points or RANSAC.

    Returns:
        The fitted calibration.
    """
    from simulation.camera import Camera
    camera = Camera()
    model = Homography(x_range_m=tuple(WORK_AREA_XY[0]), y_range_m=tuple(WORK_AREA_XY[1]),
                       z_levels_m=(0.03, 0.10, 0.20), table_z_m=TABLE_Z, nx=4, ny=4)
    for index, xyz in enumerate(model.points):
        model.record(index, tuple(camera.project(xyz)), tuple(xyz))
    model.calculate(validation_fraction=0.0, ransac=False)
    return model


def perceive_turntable(robot, calibration: Homography, count: int, interval: float,
                       out: Path, log: Log, truth, record: dict) -> PerceptionResult:
    """Run phase 1: images of the spinning puzzle -> BaseMeasurements -> TurntableModel.

    Saves every frame and an image of the fitted orbit (orbit.png) in @out.

    Args:
        robot: The robot or the simulator (`grab_image()`, `camera_delay` [s]).
        calibration: The camera calibration.
        count: Number of images.
        interval: Time between the images [s].
        out: Directory for the images.
        log: The run's log.
        truth: The simulator's truth (`simulation.diagnostics`) to compare with, or
            None on the real robot.
        record: The run record; the detections, the model and the fit residuals are
            added to it.

    Returns:
        The turntable model with its residuals [m], [rad] and the exposure times [s].

    Raises:
        PhaseFailed: Fewer than MIN_DETECTIONS images showed the markers.
    """
    marker_z = calibration.table_z_m + MARKER_HEIGHT_ABOVE_TABLE_M
    measurements, image = measure_frames(robot, calibration, marker_z, count, interval, out,
                                         log, truth, record)
    if len(measurements) < MIN_DETECTIONS:
        raise PhaseFailed(f"Puzzle not sufficiently in view: the markers in only "
                          f"{len(measurements)} of {count} images (at least {MIN_DETECTIONS} "
                          f"needed)")

    log("P1.3: fit_orbit")
    fit = fit_orbit(measurements)
    cv2.imwrite(str(out / "orbit.png"), draw_orbit(image, fit, measurements, calibration, marker_z))
    log_fit(fit, log, record)
    if truth is not None:
        from simulation.diagnostics import compare_model_with_truth
        compare_model_with_truth(fit.model, truth, log, record)
    times = [float(m.t_capture) for m in measurements]
    record["fit_for_margins"] = {"xy_rmse_m": float(fit.xy_rmse_m),
                                 "yaw_rmse_rad": float(fit.yaw_rmse_rad), "times": times}
    return PerceptionResult(fit.model, float(fit.xy_rmse_m), float(fit.yaw_rmse_rad), times)


def measure_frames(robot, calibration: Homography, marker_z: float, count: int,
                   interval: float, out: Path, log: Log, truth, record: dict
                   ) -> tuple[list[BaseMeasurement], np.ndarray | None]:
    """Capture the image series and measure the base in every frame.

    Each frame is saved as frame_NN.png in @out; with @truth, every measurement's error
    is logged and the maxima recorded.

    Args:
        robot: The robot or the simulator (`grab_image()`, `camera_delay` [s]).
        calibration: The camera calibration.
        marker_z: Height of the marker plane in the robot frame [m].
        count: Number of images.
        interval: Time between the images [s].
        out: Directory for the images.
        log: The run's log.
        truth: The simulator's truth, or None.
        record: The run record ("detections", "measurement_error").

    Returns:
        The measurements (frames without markers skipped) and the last image (None if
        there was none).
    """
    detector = ArucoBlockDetector()
    measurements: list[BaseMeasurement] = []
    xy_err, yaw_err, image = [], [], None
    log(f"P1.2: {count} images, {interval:.1f} s apart")
    for k, (t_capture, image) in enumerate(
            capture_series(robot.grab_image, count, interval, robot.camera_delay)):
        cv2.imwrite(str(out / f"frame_{k:02d}.png"), image)
        m = measure_base(image, t_capture, detector, calibration, marker_z)
        if m is None:
            log(f"  frame {k:02d}: no markers")
            continue
        measurements.append(m)
        line = f"  frame {k:02d}: {m.n_markers} marker(s), xy {np.round(m.xy, 4)}, yaw {deg(m.yaw)}"
        if truth is not None:
            from simulation.diagnostics import measurement_error
            e_xy, e_yaw = measurement_error(truth, m, t_capture)
            xy_err.append(e_xy)
            yaw_err.append(e_yaw)
            line += f" | truth error {mm(xy_err[-1])}, {deg(yaw_err[-1])}"
        log(line)
    record["detections"] = f"{len(measurements)}/{count}"
    if xy_err:
        record["measurement_error"] = {"xy_max_mm": 1000 * max(xy_err),
                                       "yaw_max_deg": float(np.rad2deg(max(yaw_err)))}
        log(f"P1.2 vs truth: xy error max {mm(max(xy_err))}, yaw error max {deg(max(yaw_err))}")
    return measurements, image


def log_fit(fit: OrbitFit, log: Log, record: dict) -> None:
    """Log the fitted model and add it to the run record (key "model").

    Args:
        fit: The orbit fit.
        log: The run's log.
        record: The run record.
    """
    model = fit.model
    log(f"  axis {np.round(model.axis_xy, 4)}, offset {np.round(model.base_offset, 4)} "
        f"(r = {mm(fit.radius_m)}), base_yaw {deg(model.base_yaw)}, direction {model.direction:+d}, "
        f"period {fit.period_s:.2f} s; residuals {mm(fit.xy_rmse_m)}, {deg(fit.yaw_rmse_rad)}")
    record["model"] = {"axis_xy": model.axis_xy.tolist(), "base_offset": model.base_offset.tolist(),
                       "base_yaw": model.base_yaw, "direction": model.direction,
                       "omega": model.omega, "period_s": fit.period_s}
