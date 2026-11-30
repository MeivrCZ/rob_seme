"""Phase 1: images of the spinning puzzle -> base measurements -> the turntable model.

Also the camera calibration's helpers: its error (for the margins) and the simulator's
exact calibration.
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

MIN_DETECTIONS = 4  # the orbit fit needs at least this many measurements


def calibration_sd(calibration: Homography) -> float:
    """The calibration's error in the table plane [m]: its RMS on the held-out points
    (Homography.validate); 0 without held-out points (the simulator's exact one)."""
    try:
        check = calibration.validate()
    except Exception:  # noqa: BLE001 - no held-out points / no samples
        return 0.0
    if not check.get("count") or "holdout" not in str(check.get("subset", "")):
        return 0.0
    return 1e-3 * float(check["xy_rmse_mm"])


def simulated_calibration() -> Homography:
    """3x4 camera matrix fitted to the simulator's camera model (camera.Camera).

    The same as Vojtech's Mainframe `simulated_homography` (a stand-in for the
    calibration from hoop images): the "calibration" of a perfect camera.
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
    """Images of the spinning puzzle -> BaseMeasurements -> TurntableModel."""
    marker_z = calibration.table_z_m + MARKER_HEIGHT_ABOVE_TABLE_M
    measurements, image = measure_frames(robot, calibration, marker_z, count, interval, out,
                                         log, truth, record)
    if len(measurements) < MIN_DETECTIONS:
        raise PhaseFailed(f"only {len(measurements)} detections (fit needs >= 4)")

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
    """The image series: each frame saved, the base measured (and judged by the truth)."""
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
    """The fitted model: logged and recorded."""
    model = fit.model
    log(f"  axis {np.round(model.axis_xy, 4)}, offset {np.round(model.base_offset, 4)} "
        f"(r = {mm(fit.radius_m)}), base_yaw {deg(model.base_yaw)}, direction {model.direction:+d}, "
        f"period {fit.period_s:.2f} s; residuals {mm(fit.xy_rmse_m)}, {deg(fit.yaw_rmse_rad)}")
    record["model"] = {"axis_xy": model.axis_xy.tolist(), "base_offset": model.base_offset.tolist(),
                       "base_yaw": model.base_yaw, "direction": model.direction,
                       "omega": model.omega, "period_s": fit.period_s}
