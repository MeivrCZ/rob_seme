"""The camera calibration: a 3D camera-to-robot projection fitted from images of the hoop.

Used by every phase that maps between the image and the robot frame: phase 1
(`perception.turntable_model`, base measurements at marker height), the phase-3 camera
tracker, the simulator's exact calibration (`perception.turntable_model.simulated_calibration`)
and the lab's calibration routine (`lab/lab_check.py calibrate`), which moves the
robot. This module DOES NOT move the robot: it plans target positions, finds the
hoop's centre in a camera frame, collects the 3D/2D measurements and fits the camera.
The class keeps its historical name `Homography`, but the model is a full 3x4
projection, not a 3x3 plane homography.

The planned positions describe the HOOP CENTRE. To generate executable target poses
(homogeneous 4x4 matrices for CRS93 IK), choose ONE fixed TCP orientation with
`Homography.set_reference_pose` or `Homography.configure_level_forward`. Every target
pose then uses this same rotation, so the hoop does not tilt or turn while scanning.

Coordinates:
    robot x, y, z: metres in ONE fixed robot coordinate frame.
    camera u, v: pixels, origin at the top-left corner.

Camera models:
    The free 3x4 projective matrix (normalised DLT, 11 parameters, no lens
    distortion, RANSAC over the training points) and a physical pinhole camera
    (square pixels, no skew, principal point at the image centre, radial distortion
    k1 when the points cover enough of the image), refined from the DLT with
    cv2.calibrateCamera. `Homography.calculate` with model="auto" keeps the one with
    the smaller held-out error.

Important:
    The measured 3D position must be the physical centre of the hoop, NOT merely the
    TCP, unless these coincide. The detected ellipse centre approximates the
    projection of the 3D circle centre. The robot base Z must be vertical if
    configure_level_forward() is used with its defaults. The TCP / tool axes depend
    on the robot setup: verify their directions before sending generated poses to
    IK or the robot.

Usage:
    From the repo root::

        uv run final/perception/homography.py

    prints the default calibration grid (the planned hoop centres); writes nothing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union
import warnings

import cv2
import numpy as np


def _rmse(errors: list[float]) -> float:
    """Root mean square of the errors."""
    return float(np.sqrt(np.mean(np.square(errors))))


@dataclass(frozen=True)
class CircleDetection:
    """One fitted hoop ellipse in full-image pixels and its detection score.

    Attributes:
        center_px: Ellipse centre (u, v) [px].
        axes_px: Full axis lengths [px] (as cv2.fitEllipse returns them).
        angle_deg: Ellipse rotation [deg].
        score: Detection score (higher is better).
    """

    center_px: tuple[float, float]
    axes_px: tuple[float, float]
    angle_deg: float
    score: float


class Homography:
    """3D projection calibration (despite the historical name, NOT a 3x3 homography).

    Attributes:
        points_m: Planned hoop-centre points (N, 3) [m].
        samples: Recorded measurements by point index: {"xyz_m": [x, y, z],
            "pixel_uv": [u, v]}.
        P: The fitted 3x4 projection matrix (unit norm), or None.
        camera: The physical camera ({"K", "dist", "rvec", "tvec", "radial"}) when it
            was chosen; it then takes precedence over P for the projections.
        image_size: (width, height) [px], needed for the physical camera model.
        table_z_m: Table height in the robot frame [m].
        z_levels_m: The grid's planes in the robot frame [m].
        train_ids: Sample indices used for fitting.
        validation_ids: Held-out sample indices.
        fit_info: Diagnostics of the last fit.
        fixed_rotation: The fixed TCP orientation for target poses (3x3), or None.
        target_poses: The TCP target poses (N, 4, 4), or None.
        last_detection: The last hoop detection of `capture_circle`.
    """

    def __init__(
        self,
        x_range_m: tuple[float, float] = (0.28, 0.46),
        y_range_m: tuple[float, float] = (-0.15, 0.15),
        z_levels_m: tuple[float, ...] = (0.10, 0.15, 0.20),
        table_z_m: float = 0.0,
        nx: int = 4,
        ny: int = 3,
        max_circle_diameter_px: float = 1500,
        min_circle_diameter_px: float = 25,
        hoop_center_in_tcp_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        image_size: Optional[tuple[int, int]] = None,
    ) -> None:
        """Set the detector limits and the hoop offset, and plan the calibration grid.

        The X/Y defaults are illustrative only; verify reachability and visibility
        before commanding any robot motion.

        Args:
            x_range_m: The grid's X range in the robot frame [m].
            y_range_m: The grid's Y range [m].
            z_levels_m: The grid's planes as heights above the table [m].
            table_z_m: Table height in the robot frame [m].
            nx: Grid points along X.
            ny: Grid points along Y.
            max_circle_diameter_px: Largest accepted hoop ellipse diameter [px].
            min_circle_diameter_px: Smallest accepted hoop ellipse diameter [px].
            hoop_center_in_tcp_m: Offset TCP -> hoop centre in TCP coordinates [m].
            image_size: (width, height) [px], needed for the physical camera model.

        Raises:
            ValueError: Invalid diameter limits or grid (see `generate_points`).
        """
        self.max_circle_diameter_px = float(max_circle_diameter_px)
        self.min_circle_diameter_px = float(min_circle_diameter_px)
        if not (0 < self.min_circle_diameter_px < self.max_circle_diameter_px):
            raise ValueError("Invalid circle diameter limits")

        # Fixed orientation of TCP expressed in robot BASE coordinates.
        # Not guessed automatically: the tool axis conventions are unknown.
        # A reference pose or verified axis convention must be provided
        # before planning target 4x4 poses.
        self.fixed_rotation: Optional[np.ndarray] = None
        self.orientation_source: Optional[str] = None
        self.hoop_center_in_tcp_m = self._check_vector(
            hoop_center_in_tcp_m, "hoop_center_in_tcp_m"
        )
        self.target_poses: Optional[np.ndarray] = None

        self.last_detection: Optional[CircleDetection] = None
        self.samples: dict[int, dict] = {}
        self.P: Optional[np.ndarray] = None
        # the physical camera (calculate(model="camera"/"auto")): K, dist, rvec, tvec
        self.camera: Optional[dict] = None
        self.image_size = None if image_size is None else (int(image_size[0]), int(image_size[1]))
        self.train_ids: list[int] = []
        self.validation_ids: list[int] = []
        self.fit_info: dict = {}
        self.generate_points(x_range_m, y_range_m, z_levels_m, nx, ny, table_z_m)

    def generate_points(
        self,
        x_range_m: tuple[float, float] = (0.28, 0.46),
        y_range_m: tuple[float, float] = (-0.15, 0.15),
        z_levels_m: tuple[float, ...] = (0.10, 0.15, 0.20),
        nx: int = 4,
        ny: int = 3,
        table_z_m: float = 0.0,
        *,
        reference_pose: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Plan nx * ny targets on each Z plane (a snake scan, plane by plane).

        Never moves the robot. Regenerating the points intentionally resets the
        collected measurements. If a fixed orientation is set, also prepares
        `target_poses` (N, 4, 4). The planned targets are not IK / collision / safety
        checked.

        Args:
            x_range_m: X range in the robot frame [m].
            y_range_m: Y range [m].
            z_levels_m: The planes as HEIGHTS ABOVE THE TABLE [m] (at least two,
                distinct).
            nx: Points along X (>= 2).
            ny: Points along Y (>= 2).
            table_z_m: Table height in the robot frame [m].
            reference_pose: Optional known good 4x4 BASE->TCP pose whose rotation
                places the hoop parallel to the table, facing the chosen fixed
                direction; its translation is ignored.

        Returns:
            The planned hoop-centre points (N, 3) [m], e.g. (36, 3) by default.

        Raises:
            ValueError: An invalid grid.
        """
        if reference_pose is not None:
            # Only the rotation of the demonstrated pose is copied.
            self.set_reference_pose(reference_pose)
        if nx < 2 or ny < 2 or len(z_levels_m) < 2:
            raise ValueError("Need nx>=2, ny>=2 and at least two different Z levels")
        if not (x_range_m[0] < x_range_m[1] and y_range_m[0] < y_range_m[1]):
            raise ValueError("X and Y ranges must be increasing")
        if len(set(z_levels_m)) != len(z_levels_m):
            raise ValueError("Z levels must be distinct")

        self.x_range_m = tuple(map(float, x_range_m))
        self.y_range_m = tuple(map(float, y_range_m))
        self.table_z_m = float(table_z_m)
        self.heights_above_table_m = np.asarray(z_levels_m, dtype=float)
        self.z_levels_m = self.heights_above_table_m + self.table_z_m
        self.nx, self.ny = int(nx), int(ny)
        self.x_positions_m = np.linspace(*self.x_range_m, self.nx)
        self.y_positions_m = np.linspace(*self.y_range_m, self.ny)

        self.xy_points_m = self._snake_grid(self.x_positions_m, self.y_positions_m)  # (12,2) with default settings
        self.points_m = np.array(
            [[x, y, z] for z in self.z_levels_m for x, y in self.xy_points_m],
            dtype=float,
        )  # (36,3)

        self.samples = {}
        self.P = None
        self.camera = None
        self.train_ids = []
        self.validation_ids = []
        self.fit_info = {}
        self._update_target_poses()
        return self.points_m.copy()

    def set_points(self, points_m: np.ndarray) -> None:
        """Replace the planned hoop-centre points; resets the measurements and target poses.

        Args:
            points_m: At least six points (N, 3) in the robot frame [m], e.g. placed by
                where they land in the image.

        Raises:
            ValueError: Fewer than six points or a wrong shape.
        """
        points_m = np.asarray(points_m, dtype=float)
        if points_m.ndim != 2 or points_m.shape[1] != 3 or len(points_m) < 6:
            raise ValueError("Expected at least six (x, y, z) points")
        self.points_m = points_m.copy()
        self.samples = {}
        self.P = None
        self.camera = None
        self.train_ids, self.validation_ids, self.fit_info = [], [], {}
        self.target_poses = None

    @staticmethod
    def _snake_grid(x_positions: np.ndarray, y_positions: np.ndarray) -> np.ndarray:
        """XY grid points ordered row by row, alternating direction, shape (nx*ny, 2)."""
        # Snake scan to avoid unnecessarily large travels between grid rows.
        xy = []
        for row, y in enumerate(y_positions):
            xs = x_positions if row % 2 == 0 else x_positions[::-1]
            for x in xs:
                xy.append((float(x), float(y)))
        return np.array(xy, dtype=float)

    @staticmethod
    def _check_vector(values, name: str) -> np.ndarray:
        """Return a copy of @values as a finite float 3-vector (@name for the error message).

        Raises:
            ValueError: Not a finite 3-vector.
        """
        vec = np.asarray(values, dtype=float)
        if vec.shape != (3,) or not np.all(np.isfinite(vec)):
            raise ValueError(f"{name} must be a finite 3-vector")
        return vec.copy()

    @staticmethod
    def _check_rotation(rotation: np.ndarray) -> np.ndarray:
        """Return a copy of a finite, right-handed 3x3 rotation matrix; raise ValueError otherwise."""
        R = np.asarray(rotation, dtype=float)
        if R.shape != (3, 3) or not np.all(np.isfinite(R)):
            raise ValueError("fixed rotation must be a finite 3x3 matrix")
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or not np.isclose(
            np.linalg.det(R), 1, atol=1e-5
        ):
            raise ValueError("fixed rotation must be a right-handed SO(3) matrix")
        return R.copy()

    def _update_target_poses(self) -> None:
        """Convert planned hoop-center XYZ to TCP 4x4 targets."""
        if self.fixed_rotation is None:
            self.target_poses = None
            return
        N = len(self.points_m)
        poses = np.tile(np.eye(4, dtype=float), (N, 1, 1))
        poses[:, :3, :3] = self.fixed_rotation
        # desired hoop position = desired TCP position + R @ hoop_offset
        correction = self.fixed_rotation @ self.hoop_center_in_tcp_m
        poses[:, :3, 3] = self.points_m - correction
        self.target_poses = poses

    def set_fixed_orientation(
        self, rotation: np.ndarray, *, source: str = "provided rotation"
    ) -> None:
        """Lock one TCP-to-base rotation for all targets (never commands motion).

        Args:
            rotation: The 3x3 rotation (proper, finite).
            source: Where it came from, for the saved file.

        Raises:
            ValueError: Not a right-handed rotation matrix.
        """
        self.fixed_rotation = self._check_rotation(rotation)
        self.orientation_source = str(source)
        self._update_target_poses()

    def set_reference_pose(self, reference_pose: np.ndarray) -> None:
        """Use the orientation of a previously checked "level, forward" pose.

        Args:
            reference_pose: A 4x4 homogeneous BASE->TCP transform, e.g.
                robot.fk(robot.get_q()) when the hoop is physically level with the
                table and facing the chosen forward direction. Only its 3x3 rotation
                is used.

        Raises:
            ValueError: Not a finite homogeneous transform with a proper rotation.
        """
        T = np.asarray(reference_pose, dtype=float)
        if T.shape != (4, 4) or not np.all(np.isfinite(T)):
            raise ValueError("reference_pose must be a finite 4x4 matrix")
        if not np.allclose(T[3, :], [0, 0, 0, 1], atol=1e-6):
            raise ValueError("reference_pose must be a homogeneous transform")
        self.set_fixed_orientation(T[:3, :3], source="taught reference pose")

    @staticmethod
    def _orthonormal_axes(normal, forward, *, context: str) -> np.ndarray:
        """Build a right-handed orthonormal frame: X forward in the hoop plane, Z normal.

        Args:
            normal: The Z direction.
            forward: The X direction (its component along @normal is removed).
            context: Name for the error messages.

        Returns:
            The 3x3 matrix with the axes as columns.

        Raises:
            ValueError: A zero normal, or forward parallel to it.
        """
        z = Homography._check_vector(normal, f"{context} normal")
        zn = np.linalg.norm(z)
        if zn < 1e-10:
            raise ValueError(f"{context} normal cannot be zero")
        z /= zn
        x = Homography._check_vector(forward, f"{context} forward")
        x -= np.dot(x, z) * z
        xn = np.linalg.norm(x)
        if xn < 1e-10:
            raise ValueError(f"{context} forward cannot be parallel to normal")
        x /= xn
        y = np.cross(z, x)
        return np.column_stack((x, y, z))

    def configure_level_forward(
        self, *,
        hoop_normal_tool: tuple[float, float, float] = (0.0, 0.0, 1.0),
        hoop_forward_tool: tuple[float, float, float] = (1.0, 0.0, 0.0),
        up_robot: tuple[float, float, float] = (0.0, 0.0, 1.0),
        forward_robot: tuple[float, float, float] = (1.0, 0.0, 0.0),
    ) -> np.ndarray:
        """Compute and set one fixed TCP orientation with the hoop plane horizontal.

        The hoop-plane normal (in TCP coordinates) is mapped to robot up, and a
        direction IN the hoop plane (in TCP coordinates) to robot forward, fixing the
        remaining yaw. The defaults ASSUME the tool's hoop normal is local +Z, its
        forward local +X, robot +Z up and +X forward. These are NOT verified for the
        real CRS93 hoop: check the physical axis directions or prefer
        `set_reference_pose` with a demonstrated pose.

        Args:
            hoop_normal_tool: The hoop's normal in TCP coordinates.
            hoop_forward_tool: A direction in the hoop plane, TCP coordinates.
            up_robot: Robot up.
            forward_robot: Robot forward.

        Returns:
            The rotation TCP -> base (3x3).
        """
        tool_frame = self._orthonormal_axes(
            hoop_normal_tool, hoop_forward_tool, context="tool"
        )
        robot_frame = self._orthonormal_axes(
            up_robot, forward_robot, context="robot"
        )
        R = robot_frame @ tool_frame.T
        self.set_fixed_orientation(R, source="level/forward axis alignment")
        return R.copy()

    def set_hoop_offset(self, hoop_center_in_tcp_m: tuple[float, float, float]) -> None:
        """Set the offset TCP -> physical hoop centre in LOCAL TCP coordinates (a 3-vector [m])."""
        self.hoop_center_in_tcp_m = self._check_vector(
            hoop_center_in_tcp_m, "hoop_center_in_tcp_m"
        )
        self._update_target_poses()

    def generate_poses(self, *, reference_pose: Optional[np.ndarray] = None) -> np.ndarray:
        """Return the N homogeneous 4x4 target TCP poses, all with ONE orientation.

        Intended for CRS93 robot.ik(pose). Does NOT check IK / limits / collisions or
        move the robot. The planned points are hoop centres; the TCP target is
        shifted by the configured TCP -> hoop offset.

        Args:
            reference_pose: Optional pose to take the orientation from (see
                `set_reference_pose`).

        Returns:
            The poses (N, 4, 4).

        Raises:
            RuntimeError: No fixed orientation is configured.
        """
        if reference_pose is not None:
            self.set_reference_pose(reference_pose)
        if self.fixed_rotation is None:
            raise RuntimeError(
                "Fixed orientation not configured. First call set_reference_pose("
                "robot.fk(robot.get_q())) with the hoop level and facing "
                "forward, or configure_level_forward() with verified axes."
            )
        return self.target_poses.copy()

    @property
    def poses(self) -> np.ndarray:
        """Copy of all planned fixed-orientation 4x4 TCP poses."""
        return self.generate_poses()

    @property
    def points(self) -> np.ndarray:
        """Copy of the planned hoop-centre positions (N, 3) [m]."""
        return self.points_m.copy()

    def capture_circle(
        self,
        frame: Optional[Union[np.ndarray, str, Path]] = None,
        *,
        camera: Optional[object] = None,
        camera_index: int = 0,
        roi: Optional[tuple[int, int, int, int]] = None,
        expected_center: Optional[tuple[float, float]] = None,
        debug_path: Optional[Union[str, Path]] = None,
    ) -> tuple[float, float]:
        """Acquire an image, detect the hoop and return its centre in ORIGINAL image pixels.

        Fits ellipses to the Canny edge contours, scores them (coverage of the
        circumference, fit, size, closeness to @expected_center, a concentric partner)
        and takes the best. Never returns a guessed (0, 0) position. Sets
        `last_detection`.

        Args:
            frame: An OpenCV image or the path to one (preferred for testing).
            camera: A cv2.VideoCapture or a callable returning an image.
            camera_index: Camera to open, only if @frame and @camera are None.
            roi: Optional (x, y, width, height) rectangle in the full image [px].
            expected_center: Optional approximate centre (u, v) [px]; a nearby ring is
                preferred.
            debug_path: If given, the detection visualisation is written there.

        Returns:
            The centre (u, v) [px].

        Raises:
            RuntimeError: Camera acquisition or hoop detection failed.
            FileNotFoundError: @frame is a path that cannot be read.
            ValueError: An invalid image or ROI.
        """
        image = self._acquire_image(frame, camera, camera_index)
        gray = self._gray_uint8(image)
        gray, offset_x, offset_y = self._crop_roi(gray, roi)

        candidates: list[CircleDetection] = []
        for contour in self._edge_contours(gray):
            candidate = self._ellipse_candidate(contour, offset_x, offset_y, expected_center)
            if candidate is not None:
                candidates.append(candidate)

        if not candidates:
            self.last_detection = None
            if debug_path is not None:
                self._save_debug(image, debug_path, None, roi)
            raise RuntimeError("Hoop not detected; inspect image or adjust ROI/lighting")

        self._boost_concentric_pairs(candidates)
        best = max(candidates, key=lambda d: d.score)
        self.last_detection = best
        if debug_path is not None:
            self._save_debug(image, debug_path, best, roi)
        return best.center_px

    @staticmethod
    def _acquire_image(frame, camera, camera_index: int):
        """Return the image given directly, read from a file path, or grabbed from a camera."""
        if frame is None:
            if camera is None:
                cap = cv2.VideoCapture(camera_index)
                try:
                    if not cap.isOpened():
                        raise RuntimeError(f"Cannot open camera #{camera_index}")
                    ok, image = cap.read()
                finally:
                    cap.release()
                if not ok:
                    raise RuntimeError("Camera returned no frame")
            else:
                output = camera() if callable(camera) else camera.read()
                if isinstance(output, tuple) and len(output) == 2:
                    ok, image = output
                    if not ok:
                        raise RuntimeError("Camera returned no frame")
                else:
                    image = output
        elif isinstance(frame, (str, Path)):
            image = cv2.imread(str(frame), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Cannot read image: {frame}")
        else:
            image = frame
        return image

    @staticmethod
    def _gray_uint8(image) -> np.ndarray:
        """Validate an OpenCV image and return it as 8-bit grayscale (a copy)."""
        if image is None or not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
            raise ValueError("Expected a valid OpenCV image")
        if image.ndim == 3:
            if image.shape[2] == 4:
                gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
            else:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        if gray.dtype != np.uint8:
            raise ValueError("Expected 8-bit image data")
        return gray

    @staticmethod
    def _crop_roi(gray: np.ndarray, roi) -> tuple[np.ndarray, int, int]:
        """Crop to the (x, y, width, height) ROI; returns the crop and its x/y offsets."""
        full_h, full_w = gray.shape
        offset_x = offset_y = 0
        if roi is not None:
            offset_x, offset_y, width, height = map(int, roi)
            if (offset_x < 0 or offset_y < 0 or width <= 0 or height <= 0
                    or offset_x + width > full_w or offset_y + height > full_h):
                raise ValueError("ROI must be entirely within image bounds")
            gray = gray[offset_y:offset_y + height, offset_x:offset_x + width]
        return gray, offset_x, offset_y

    @staticmethod
    def _edge_contours(gray: np.ndarray):
        """Contours of the Canny edges, with thresholds adapted to the image brightness."""
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
        # Adaptive enough for a moderately varying scene without expensive
        # Hough-transform scans over all possible 750px radii.
        median = float(np.median(blurred))
        lower = max(20, int(0.65 * median))
        upper = min(255, max(lower + 35, int(1.35 * median)))
        edges = cv2.Canny(blurred, lower, upper)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        return contours

    def _ellipse_candidate(
        self, contour: np.ndarray, offset_x: int, offset_y: int,
        expected_center: Optional[tuple[float, float]],
    ) -> Optional[CircleDetection]:
        """Fit an ellipse to one contour and score it; None if it is not a plausible hoop edge."""
        if len(contour) < 30:
            return None
        perimeter = cv2.arcLength(contour, True)
        if perimeter < np.pi * self.min_circle_diameter_px * 0.55:
            return None
        if len(contour) < 5:
            return None
        (cx, cy), (a, b), theta = cv2.fitEllipse(contour)
        diameter = max(a, b)
        small_diameter = min(a, b)
        if not (self.min_circle_diameter_px <= diameter <= self.max_circle_diameter_px):
            return None
        if small_diameter / diameter < 0.42:
            return None

        # Check that the contour actually follows a fitted ellipse, and
        # covers most of its circumference (not just a small arc).
        ex, ey = self._ellipse_coordinates(contour, cx, cy, a, b, theta)
        radial_error = float(np.median(np.abs(np.hypot(ex, ey) - 1.0)))
        if radial_error > 0.15:
            return None
        angles = (np.arctan2(ey, ex) + 2 * np.pi) % (2 * np.pi)
        occupied = np.unique(np.floor(angles * 24 / (2 * np.pi)).astype(int)).size
        coverage = occupied / 24
        if coverage < 0.70:
            return None

        full_center = (float(cx + offset_x), float(cy + offset_y))
        size_score = min(1.0, np.sqrt(diameter / self.max_circle_diameter_px))
        score = (4.0 * coverage + 2.0 * max(0.0, 1 - 6 * radial_error)
                 + 1.8 * size_score)
        if expected_center is not None:
            distance = np.hypot(full_center[0] - expected_center[0],
                                full_center[1] - expected_center[1])
            score += 5.0 * np.exp(-distance / max(40.0, diameter * 0.5))
        return CircleDetection(
            center_px=full_center, axes_px=(float(a), float(b)),
            angle_deg=float(theta), score=float(score),
        )

    @staticmethod
    def _ellipse_coordinates(contour, cx, cy, a, b, theta) -> tuple[np.ndarray, np.ndarray]:
        """Contour points in the fitted ellipse's frame, scaled so the ellipse is the unit circle."""
        pts = contour[:, 0, :].astype(float)
        dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
        ct = np.cos(np.deg2rad(theta))
        st = np.sin(np.deg2rad(theta))
        xr = ct * dx + st * dy
        yr = -st * dx + ct * dy
        return xr / (a / 2), yr / (b / 2)

    @staticmethod
    def _boost_concentric_pairs(candidates: list[CircleDetection]) -> None:
        """Raise (in place) the score of candidates with a concentric partner of similar size."""
        # Prefer pairs of concentric ellipses (the two edges of the same hoop).
        for i, candidate in enumerate(candidates):
            for j, other in enumerate(candidates):
                if i == j:
                    continue
                center_sep = np.hypot(*(np.subtract(candidate.center_px, other.center_px)))
                if center_sep < 0.035 * max(candidate.axes_px) and (
                    0.65 < max(other.axes_px) / max(candidate.axes_px) < 1.35
                ):
                    candidates[i] = CircleDetection(
                        candidate.center_px, candidate.axes_px,
                        candidate.angle_deg, candidate.score + 0.6,
                    )
                    break

    @staticmethod
    def _save_debug(image, path, detection, roi):
        """Write a visualisation of the ROI and the detection (or its absence) to path."""
        debug = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
        if debug.shape[2] == 4:
            debug = cv2.cvtColor(debug, cv2.COLOR_BGRA2BGR)
        if roi is not None:
            x, y, w, h = roi
            cv2.rectangle(debug, (x, y), (x + w, y + h), (255, 180, 0), 2)
        if detection is not None:
            ellipse = (detection.center_px, detection.axes_px, detection.angle_deg)
            cv2.ellipse(debug, ellipse, (0, 255, 0), 3)
            u, v = detection.center_px
            cv2.drawMarker(debug, (round(u), round(v)), (0, 0, 255),
                           cv2.MARKER_CROSS, 30, 2)
            cv2.putText(debug, f"({u:.1f}, {v:.1f})", (round(u) + 10, round(v) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(debug, "HOOP NOT FOUND", (25, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), debug):
            raise RuntimeError(f"Cannot write debug image: {path}")

    def record(
        self,
        point_index: int,
        pixel_uv: tuple[float, float],
        actual_xyz_m: Optional[tuple[float, float, float]] = None,
        *,
        replace: bool = False,
    ) -> None:
        """Add the measurement of one planned point; invalidates the current fit.

        Args:
            point_index: Index of the planned point.
            pixel_uv: The detected hoop centre (u, v) [px].
            actual_xyz_m: The physical hoop centre from the robot's forward kinematics,
                read AFTER the robot has stopped [m] (not the TCP if they differ). None
                uses the planned point as a LESS ACCURATE fallback (with a warning).
            replace: Allow overwriting an existing measurement.

        Raises:
            IndexError: An invalid point index.
            ValueError: The point is already measured (without @replace), or the
                values are not finite.
        """
        idx = int(point_index)
        if idx < 0 or idx >= len(self.points_m):
            raise IndexError("Invalid planned point index")
        if idx in self.samples and not replace:
            raise ValueError(f"Point {idx} already measured; pass replace=True")
        if actual_xyz_m is None:
            warnings.warn("Using TARGET rather than measured 3D position", RuntimeWarning,
                          stacklevel=2)
            xyz = self.points_m[idx].copy()
        else:
            xyz = np.asarray(actual_xyz_m, dtype=float)
        uv = np.asarray(pixel_uv, dtype=float)
        if xyz.shape != (3,) or uv.shape != (2,) or not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(uv)):
            raise ValueError("Expected finite actual_xyz_m=(x,y,z) and pixel_uv=(u,v)")
        self.samples[idx] = {"xyz_m": xyz.tolist(), "pixel_uv": uv.tolist()}
        # Data changed: existing calibration is now stale.
        self.P = None
        self.camera = None
        self.train_ids.clear()
        self.validation_ids.clear()
        self.fit_info = {}

    @staticmethod
    def _normalize(points: np.ndarray, what: str):
        """Hartley normalisation: centre the points, scale their mean distance to sqrt(dim).

        Args:
            points: The points (N, dim).
            what: Their name, for the error message.

        Returns:
            The (dim+1)x(dim+1) transform and the normalised homogeneous points.

        Raises:
            ValueError: All points coincide.
        """
        dim = points.shape[1]
        centroid = points.mean(axis=0)
        mean_distance = np.linalg.norm(points - centroid, axis=1).mean()
        if mean_distance < 1e-12:
            raise ValueError(f"All {what} points coincide")
        s = np.sqrt(dim) / mean_distance
        T = np.eye(dim + 1)
        T[:dim, :dim] *= s
        T[:dim, dim] = -s * centroid
        points_h = np.column_stack((points, np.ones(len(points))))
        return T, (T @ points_h.T).T

    @classmethod
    def _fit_dlt(cls, xyz: np.ndarray, uv: np.ndarray) -> np.ndarray:
        """Fit the 3x4 projection matrix (unit norm) to 3D/2D pairs by the normalised DLT.

        Args:
            xyz: Robot-frame points (N, 3) [m], N >= 6, not coplanar.
            uv: Their pixels (N, 2) [px].

        Returns:
            The projection matrix.

        Raises:
            ValueError: Too few or coplanar points.
        """
        if len(xyz) < 6:
            raise ValueError("At least six 3D/2D correspondences are needed")
        if np.linalg.matrix_rank(np.column_stack((xyz, np.ones(len(xyz))))) < 4:
            raise ValueError("Calibration points must not all lie in one plane")
        T3, Xn = cls._normalize(xyz, "robot")
        T2, xn = cls._normalize(uv, "pixel")
        A = np.zeros((len(xyz) * 2, 12), dtype=float)
        for i, (X, q) in enumerate(zip(Xn, xn)):
            u, v = q[0], q[1]
            A[2 * i, 0:4] = X
            A[2 * i, 8:12] = -u * X
            A[2 * i + 1, 4:8] = X
            A[2 * i + 1, 8:12] = -v * X
        _, _, vt = np.linalg.svd(A, full_matrices=False)
        P_norm = vt[-1].reshape(3, 4)
        P = np.linalg.inv(T2) @ P_norm @ T3
        P /= np.linalg.norm(P)
        return P

    @staticmethod
    def _project_many(P: np.ndarray, xyz: np.ndarray) -> np.ndarray:
        """Project (N,3) points to (N,2) pixels; NaN for points at infinity."""
        points_h = np.column_stack((xyz, np.ones(len(xyz))))
        q = (P @ points_h.T).T
        uv = np.full((len(xyz), 2), np.nan)
        valid = np.abs(q[:, 2]) > 1e-12
        uv[valid] = q[valid, :2] / q[valid, 2, None]
        return uv

    def calculate(
        self,
        validation_fraction: float = 0.25,
        *,
        ransac: bool = True,
        ransac_threshold_px: float = 8.0,
        ransac_iterations: int = 400,
        random_seed: int = 42,
        model: str = "auto",
    ) -> np.ndarray:
        """Estimate the camera from the recorded 3D/2D pairs.

        By default 25 % of the measurements are held out for INDEPENDENT validation,
        about the same proportion at each calibrated height; robust RANSAC is applied
        to the remaining training points.

        Args:
            validation_fraction: Fraction held out, in [0, 0.8).
            ransac: Use RANSAC (needs at least 8 training points).
            ransac_threshold_px: Inlier threshold [px].
            ransac_iterations: RANSAC iterations.
            random_seed: Seed of the hold-out choice and RANSAC.
            model: "dlt" (the free 3x4 matrix), "camera" (the physical camera refined
                from it, see the module doc; needs image_size) or "auto" (the camera
                if its held-out error is not larger, else the DLT).

        Returns:
            A copy of the projection matrix P (of the chosen model, without distortion).

        Raises:
            ValueError: Invalid arguments or too few measurements; with
                model="camera", a failed camera fit.
            RuntimeError: RANSAC found too few consistent points.
        """
        if model not in ("dlt", "camera", "auto"):
            raise ValueError("model must be 'dlt', 'camera' or 'auto'")
        if not (0.0 <= validation_fraction < 0.8):
            raise ValueError("validation_fraction must be in [0,0.8)")
        ids = sorted(self.samples)
        if len(ids) < 6:
            raise ValueError("Need at least six recorded 3D/2D measurements")
        rng = np.random.default_rng(random_seed)
        validation = self._holdout_ids(ids, validation_fraction, rng)
        validation_set = set(validation)
        train = [i for i in ids if i not in validation_set]
        if len(train) < 6:
            raise ValueError("Too few training measurements; lower validation_fraction")
        xyz = np.asarray([self.samples[i]["xyz_m"] for i in train], dtype=float)
        uv = np.asarray([self.samples[i]["pixel_uv"] for i in train], dtype=float)

        if ransac and len(train) >= 8:
            P, best = self._fit_ransac(xyz, uv, rng, ransac_threshold_px, ransac_iterations)
            inlier_ids = [i for i, good in zip(train, best) if good]
        else:
            P = self._fit_dlt(xyz, uv)
            inlier_ids = train[:]

        self.P = P
        self.camera = None
        self.train_ids = train
        self.validation_ids = sorted(validation)
        self.fit_info = {
            "training_count": len(train),
            "inlier_count": len(inlier_ids),
            "rejected_ids": [i for i in train if i not in inlier_ids],
            "validation_count": len(validation),
            "model": "3x4 pinhole projective matrix (normalized DLT)",
        }
        if model != "dlt":
            self._refine_camera(model, inlier_ids, train, ransac_threshold_px)
        return self.P.copy()

    # --- the physical camera model ---

    def _refine_camera(self, model: str, inlier_ids: list[int], train: list[int],
                       threshold_px: float) -> None:
        """Fit the physical camera from the DLT and keep it or not.

        Fits on the DLT's inliers, takes back the training points it explains (within
        @threshold_px), refits; keeps it (model "camera") or keeps it only if its
        held-out error is not larger than the DLT's ("auto"). Records the outcome in
        fit_info["camera_model"].

        Args:
            model: "camera" or "auto".
            inlier_ids: The DLT's inlier sample indices.
            train: The training sample indices.
            threshold_px: Inlier threshold [px].

        Raises:
            ValueError: With model "camera", no image_size or a failed fit.
        """
        if self.image_size is None:
            if model == "camera":
                raise ValueError("The camera model needs image_size")
            self.fit_info["camera_model"] = "not fitted (image_size unknown)"
            return
        dlt = self.validate(use_training=not self.validation_ids)["pixel_rmse"]
        try:
            camera = self._fit_camera(inlier_ids)
            self.camera = camera
            err = {i: self._sample_errors(self.samples[i])[0] for i in train}
            ids = [i for i in train if err[i] < threshold_px]
            if len(ids) >= 8 and set(ids) != set(inlier_ids):
                self.camera = self._fit_camera(ids)
            else:
                ids = inlier_ids
            cam = self.validate(use_training=not self.validation_ids)["pixel_rmse"]
        except (cv2.error, np.linalg.LinAlgError, ValueError) as error:
            self.camera = None
            if model == "camera":
                raise
            self.fit_info["camera_model"] = f"failed ({error})"
            return
        info = {"fitted_on": sorted(ids), "k1": self.camera["dist"][0],
                "focal_px": self.camera["K"][0][0], "radial_distortion": self.camera["radial"],
                "heldout_px_rmse": cam, "dlt_heldout_px_rmse": dlt}
        if model == "auto" and cam > dlt:
            self.camera = None
            info["chosen"] = False
        else:
            info["chosen"] = True
            self.P = self._camera_P(self.camera)
            self.fit_info["model"] = ("pinhole camera: square pixels, no skew, principal "
                                      "point at the image centre"
                                      + (", radial distortion k1" if self.camera["radial"] else ""))
            self.fit_info["rejected_ids"] = [i for i in train if i not in ids]
            self.fit_info["inlier_count"] = len(ids)
        self.fit_info["camera_model"] = info

    def _fit_camera(self, ids: list[int]) -> dict:
        """Run cv2.calibrateCamera on the samples @ids, started from the current DLT matrix.

        Returns:
            The camera: {"K", "dist", "rvec", "tvec" (lists), "radial" (k1 fitted)}.
        """
        xyz = np.asarray([self.samples[i]["xyz_m"] for i in ids], dtype=np.float64)
        uv = np.asarray([self.samples[i]["pixel_uv"] for i in ids], dtype=np.float64)
        w, h = self.image_size
        K0, R0, t0 = self._decompose(self._calibrated_P())
        f = 0.5 * (K0[0, 0] + K0[1, 1])
        K0 = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
        # Radial distortion only when the points span enough of the image to fix it.
        spread = np.ptp(uv, axis=0) / np.array([w, h])
        radial = bool(len(ids) >= 12 and spread.min() > 0.5)
        flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_USE_EXTRINSIC_GUESS
                 | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_FIX_PRINCIPAL_POINT
                 | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
        if not radial:
            flags |= cv2.CALIB_FIX_K1
        rvec0, _ = cv2.Rodrigues(R0)
        _, K, dist, rvecs, tvecs = cv2.calibrateCamera(
            [xyz.astype(np.float32).reshape(-1, 1, 3)], [uv.astype(np.float32).reshape(-1, 1, 2)],
            (w, h), K0, np.zeros(5), [rvec0], [t0.reshape(3, 1)], flags=flags)
        return {"K": K.tolist(), "dist": dist.ravel().tolist(),
                "rvec": np.asarray(rvecs[0]).ravel().tolist(),
                "tvec": np.asarray(tvecs[0]).ravel().tolist(), "radial": radial}

    @staticmethod
    def _decompose(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decompose a 3x4 projection matrix into K (K[2,2] = 1), R (proper rotation) and t."""
        import scipy.linalg
        K, R = scipy.linalg.rq(P[:, :3])
        S = np.diag(np.sign(np.diag(K)))
        K, R = K @ S, S @ R
        t = np.linalg.solve(K, P[:, 3])
        if np.linalg.det(R) < 0:
            R, t = -R, -t
        return K / K[2, 2], R, t

    @staticmethod
    def _camera_P(camera: dict) -> np.ndarray:
        """Return K [R | t] of a camera dict (without its distortion), unit norm."""
        R, _ = cv2.Rodrigues(np.asarray(camera["rvec"], dtype=float))
        P = np.asarray(camera["K"]) @ np.column_stack((R, np.asarray(camera["tvec"], dtype=float)))
        return P / np.linalg.norm(P)

    def _holdout_ids(self, ids: list[int], validation_fraction: float,
                     rng: np.random.Generator) -> list[int]:
        """Randomly pick about @validation_fraction of the samples at each Z level for validation.

        Args:
            ids: The sample indices.
            validation_fraction: Fraction to hold out (0: none).
            rng: The random generator (its state advances).

        Returns:
            The held-out indices.
        """
        validation: list[int] = []
        if validation_fraction:
            groups: dict[int, list[int]] = {}
            for idx in ids:
                z = self.samples[idx]["xyz_m"][2]
                group = int(np.argmin(abs(self.z_levels_m - z)))
                groups.setdefault(group, []).append(idx)
            for group_ids in groups.values():
                n_val = int(round(len(group_ids) * validation_fraction))
                if n_val:
                    validation.extend(rng.choice(group_ids, n_val, replace=False).tolist())
        return validation

    def _fit_ransac(self, xyz: np.ndarray, uv: np.ndarray, rng: np.random.Generator,
                    threshold_px: float, iterations: int) -> tuple[np.ndarray, np.ndarray]:
        """Fit by RANSAC over 8-point DLT fits, then refit on the inliers.

        The best trial has the most inliers, ties broken by the smaller median error.

        Args:
            xyz: Robot-frame points (N, 3) [m].
            uv: Their pixels (N, 2) [px].
            rng: The random generator.
            threshold_px: Inlier threshold [px].
            iterations: Number of trials.

        Returns:
            (P, inlier mask (N,)).

        Raises:
            RuntimeError: Fewer than six consistent points.
        """
        best = np.zeros(len(xyz), dtype=bool)
        best_median = float("inf")
        for _ in range(iterations):
            subset = rng.choice(len(xyz), 8, replace=False)
            try:
                trial = self._fit_dlt(xyz[subset], uv[subset])
            except (np.linalg.LinAlgError, ValueError):
                continue
            err = np.linalg.norm(self._project_many(trial, xyz) - uv, axis=1)
            inliers = np.isfinite(err) & (err < threshold_px)
            n_inliers = int(inliers.sum())
            median = float(np.median(err[inliers])) if n_inliers else float("inf")
            if n_inliers > int(best.sum()) or (n_inliers == int(best.sum()) and median < best_median):
                best, best_median = inliers, median
        if best.sum() < 6:
            raise RuntimeError("RANSAC could not find enough consistent calibration points")
        # One additional iteration refines inliers after fitting to best subset.
        P = self._fit_dlt(xyz[best], uv[best])
        err = np.linalg.norm(self._project_many(P, xyz) - uv, axis=1)
        refined = np.isfinite(err) & (err < threshold_px)
        if refined.sum() >= 6:
            P = self._fit_dlt(xyz[refined], uv[refined])
            best = refined
        return P, best

    def _calibrated_P(self) -> np.ndarray:
        """The fitted projection matrix; raise if there is none yet."""
        if self.P is None:
            raise RuntimeError("Calibration not calculated or loaded")
        return self.P

    def robot_to_pixel(self, x: float, y: float, z: float) -> tuple[float, float]:
        """Project a robot-frame 3D point to camera pixels.

        Uses the physical camera (with its distortion) when it was chosen, else P.

        Args:
            x: X [m].
            y: Y [m].
            z: Z [m].

        Returns:
            (u, v) [px].

        Raises:
            RuntimeError: No calibration yet.
            ValueError: The point projects to infinity.
        """
        if self.camera is not None:
            c = self.camera
            uv, _ = cv2.projectPoints(np.array([[[x, y, z]]], dtype=float),
                                      np.asarray(c["rvec"], dtype=float),
                                      np.asarray(c["tvec"], dtype=float),
                                      np.asarray(c["K"], dtype=float),
                                      np.asarray(c["dist"], dtype=float))
            return float(uv[0, 0, 0]), float(uv[0, 0, 1])
        uv_h = self._calibrated_P() @ np.array([x, y, z, 1.0], dtype=float)
        if abs(uv_h[2]) < 1e-12:
            raise ValueError("Point projects to infinity")
        return float(uv_h[0] / uv_h[2]), float(uv_h[1] / uv_h[2])

    def pixel_to_robot(self, u: float, v: float, z: float) -> tuple[float, float]:
        """Intersect the camera ray through pixel (u, v) with the robot-frame plane Z = z.

        Needs a known Z: a single pixel alone cannot determine a 3D position.

        Args:
            u: Pixel x [px].
            v: Pixel y [px].
            z: Height of the plane in the robot frame [m].

        Returns:
            (x, y) [m].

        Raises:
            RuntimeError: No calibration yet.
            ValueError: The ray is almost parallel to the plane.
        """
        if self.camera is not None:
            c = self.camera
            K, dist = np.asarray(c["K"], dtype=float), np.asarray(c["dist"], dtype=float)
            # The distorted normalised point, undistorted by fixed-point iteration (the
            # model has only k1: x_d = x (1 + k1 r^2)).
            d = np.linalg.solve(K, np.array([u, v, 1.0]))[:2]
            n = d.copy()
            for _ in range(100):
                n = d / (1.0 + dist[0] * float(n @ n))
            R, _ = cv2.Rodrigues(np.asarray(c["rvec"], dtype=float))
            centre = -R.T @ np.asarray(c["tvec"], dtype=float)
            ray = R.T @ np.array([n[0], n[1], 1.0])
            if abs(ray[2]) < 1e-9:
                raise ValueError("Camera ray is almost parallel to the requested Z-plane")
            s_ = (z - centre[2]) / ray[2]
            return float(centre[0] + s_ * ray[0]), float(centre[1] + s_ * ray[1])
        p = self._calibrated_P()
        M = np.array([
            [u * p[2, 0] - p[0, 0], u * p[2, 1] - p[0, 1]],
            [v * p[2, 0] - p[1, 0], v * p[2, 1] - p[1, 1]],
        ], dtype=float)
        b = np.array([
            p[0, 2] * z + p[0, 3] - u * (p[2, 2] * z + p[2, 3]),
            p[1, 2] * z + p[1, 3] - v * (p[2, 2] * z + p[2, 3]),
        ])
        if np.linalg.cond(M) > 1e10:
            raise ValueError("Camera ray is almost parallel to the requested Z-plane")
        x, y = np.linalg.solve(M, b)
        return float(x), float(y)

    def pixel_to_robot_at_height(self, u: float, v: float, height_above_table_m: float) -> tuple[float, float]:
        """Return `pixel_to_robot` (x, y) [m] at a height ABOVE the table [m] instead of a robot Z."""
        return self.pixel_to_robot(u, v, self.table_z_m + height_above_table_m)

    def validate(self, use_training: bool = False) -> dict:
        """Return the pixel reprojection and the XY reconstruction errors.

        Uses the held-out points (not seen by `calculate`); without them, falls back
        to the training points and labels those errors as not independent.

        Args:
            use_training: Force the evaluation on the training points.

        Returns:
            {"subset", "count", "pixel_rmse", "pixel_mean", "pixel_max" [px],
            "xy_rmse_mm", "xy_mean_mm", "xy_max_mm" [mm], "per_point"}.

        Raises:
            RuntimeError: No calibration yet.
            ValueError: No points to evaluate.
        """
        if self.P is None and self.camera is None:
            raise RuntimeError("Call calculate() before validate()")
        if self.validation_ids and not use_training:
            ids = self.validation_ids
            subset_label = "holdout (independent)"
        else:
            ids = self.train_ids if self.train_ids else sorted(self.samples)
            subset_label = "training (NOT independent)"
        px_errors = []
        mm_errors = []
        per_point = []
        for idx in ids:
            px_error, mm_error = self._sample_errors(self.samples[idx])
            px_errors.append(px_error)
            mm_errors.append(mm_error)
            per_point.append({"point_index": idx, "error_px": px_error,
                              "error_xy_mm": mm_error})
        if not px_errors:
            raise ValueError("No points available to validate")
        return {
            "subset": subset_label,
            "count": len(ids),
            "pixel_rmse": _rmse(px_errors),
            "pixel_mean": float(np.mean(px_errors)),
            "pixel_max": float(np.max(px_errors)),
            "xy_rmse_mm": _rmse(mm_errors),
            "xy_mean_mm": float(np.mean(mm_errors)),
            "xy_max_mm": float(np.max(mm_errors)),
            "per_point": per_point,
        }

    def _sample_errors(self, sample: dict) -> tuple[float, float]:
        """Reprojection error [px] and XY reconstruction error at the sample's Z [mm] of one sample."""
        x, y, z = sample["xyz_m"]
        u, v = sample["pixel_uv"]
        pu, pv = self.robot_to_pixel(x, y, z)
        px_error = float(np.hypot(pu - u, pv - v))
        rx, ry = self.pixel_to_robot(u, v, z)
        mm_error = float(1000 * np.hypot(rx - x, ry - y))
        return px_error, mm_error

    def save(self, path: Union[str, Path] = "homography_calibration.json") -> None:
        """Save the settings, the planned points, the samples and the fit to a JSON file at @path."""
        data = {
            "version": 3,
            "units": {"robot": "m", "camera": "px"},
            "config": self._config(),
            "points_m": self.points_m.tolist(),
            "samples": {str(i): s for i, s in sorted(self.samples.items())},
            "P": None if self.P is None else self.P.tolist(),
            "camera": self.camera,
            "train_ids": self.train_ids,
            "validation_ids": self.validation_ids,
            "fit_info": self.fit_info,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _config(self) -> dict:
        """The constructor settings and fixed orientation, as saved in the "config" entry."""
        return {
            "x_range_m": list(self.x_range_m),
            "y_range_m": list(self.y_range_m),
            "z_levels_m": self.heights_above_table_m.tolist(),
            "table_z_m": self.table_z_m,
            "nx": self.nx, "ny": self.ny,
            "min_circle_diameter_px": self.min_circle_diameter_px,
            "max_circle_diameter_px": self.max_circle_diameter_px,
            "hoop_center_in_tcp_m": self.hoop_center_in_tcp_m.tolist(),
            "image_size": None if self.image_size is None else list(self.image_size),
            "fixed_rotation": (None if self.fixed_rotation is None
                               else self.fixed_rotation.tolist()),
            "orientation_source": self.orientation_source,
        }

    @classmethod
    def load(cls, path: Union[str, Path] = "homography_calibration.json") -> "Homography":
        """Restore a calibration from a JSON file written by `save`.

        Args:
            path: The file.

        Returns:
            The calibration.

        Raises:
            ValueError: An unsupported file version.
        """
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("version") not in (1, 2, 3):
            raise ValueError("Unsupported calibration file version")
        c = data["config"]
        obj = cls(
            x_range_m=tuple(c["x_range_m"]), y_range_m=tuple(c["y_range_m"]),
            z_levels_m=tuple(c["z_levels_m"]), table_z_m=c.get("table_z_m", 0.0),
            nx=c["nx"], ny=c["ny"],
            max_circle_diameter_px=c["max_circle_diameter_px"],
            min_circle_diameter_px=c["min_circle_diameter_px"],
            hoop_center_in_tcp_m=c.get("hoop_center_in_tcp_m", (0, 0, 0)),
            image_size=c.get("image_size"),
        )
        obj.points_m = np.asarray(data["points_m"], dtype=float)
        if c.get("fixed_rotation") is not None:
            obj.set_fixed_orientation(
                np.asarray(c["fixed_rotation"], dtype=float),
                source=c.get("orientation_source") or "loaded",
            )
        obj._update_target_poses()
        obj.samples = {int(i): s for i, s in data["samples"].items()}
        obj.P = None if data["P"] is None else np.asarray(data["P"], dtype=float)
        obj.camera = data.get("camera")
        obj.train_ids = list(data.get("train_ids", []))
        obj.validation_ids = list(data.get("validation_ids", []))
        obj.fit_info = dict(data.get("fit_info", {}))
        return obj


def main() -> None:
    """Print the default calibration grid."""
    homography = Homography()
    print("Planned (not safety-checked!) 3D points in meters:")
    for i, xyz in enumerate(homography.points):
        print(f"{i:2d}: X={xyz[0]:.3f}  Y={xyz[1]:.3f}  Z={xyz[2]:.3f}")
    print(f"\nTotal points: {len(homography.points)}")
    print("No robot motion is performed by this module.")
    print("Before planning full poses, set_reference_pose(T_base_tcp) "
          "or configure_level_forward() with verified tool axes.")


if __name__ == "__main__":
    main()
