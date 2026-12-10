"""Locate the centre and rotation of the base (the "block") in an image from its ArUco markers.

Phase 1 (perception) and the phase-3 camera tracker measure the base on the turntable
with this detector; `perception.turntable_orbit.measure_base_pose` maps its result to
the robot frame. It works with one or two visible markers: with one, the centre is
found from the marker's calibrated offset to the centre, in the marker's own plane.

Markers: DICT_4X4_50, ID 1 (top left), ID 2 (bottom right). The default geometry is
calibrated from a 1920 x 1200 reference photograph. Coordinates are pixels (x right,
y down); the angle is in degrees, positive clockwise in the image. No camera
calibration is needed for image coordinates; for higher accuracy, undistort the
images beforehand.

Usage:
    From the project root (final/)::

        uv run perception/aruco_block_detector.py IMAGE [--output FILE]
        uv run perception/aruco_block_detector.py IMAGE --calibrate --config FILE

    The first form prints the detection and writes a visualisation (default
    detekce_bloku.png in the current directory); --config FILE loads the marker
    offsets from a JSON file. The second recalibrates the offsets from an image
    with both markers visible and saves them to FILE.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class BlockPose:
    """Result of one detection.

    Attributes:
        center_px: The block's centre (x, y), rounded [px].
        angle_deg: Angle of the markers' x axis against the image horizontal,
            positive clockwise [deg].
        visible_ids: The detected marker IDs, sorted.
        corners_by_id: The corners (4x2 [px]: top left, top right, bottom right,
            bottom left) of each detected marker.
    """

    center_px: tuple[int, int]
    angle_deg: float
    visible_ids: tuple[int, ...]
    corners_by_id: dict[int, np.ndarray] = field(repr=False)


class ArucoBlockDetector:
    """Block detector that also works reliably with a single visible marker.

    The offset from a marker to the block centre is in the marker's local units:
    (u, v) = (0, 0) at the marker's top-left corner and (1, 1) at the bottom-right.
    A homography per marker maps this offset into the current image.

    The default offsets were computed from the reference photograph. When the marker
    layout or size changes, call `calibrate` on an image with both markers visible.

    Attributes:
        offsets_uv: The block centre in each marker's local units, by marker ID.
    """

    DICTIONARY = cv2.aruco.DICT_4X4_50

    # Position of the block centre in the frame of each marker.
    # Values are relative to the marker size, not pixels.
    DEFAULT_OFFSETS_UV = {
        1: (1.4329242, 1.4250765),
        2: (-0.4343172, -0.4452172),
    }

    _UNIT_SQUARE = np.array(
        [[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32
    )

    def __init__(self, calibration_file: str | Path | None = None):
        """Create the ArUco detector (sub-pixel corner refinement).

        Args:
            calibration_file: A JSON file with the marker offsets (see
                `save_calibration`); None keeps DEFAULT_OFFSETS_UV.
        """
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        aruco_dict = cv2.aruco.getPredefinedDictionary(self.DICTIONARY)
        self._detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        self.offsets_uv = dict(self.DEFAULT_OFFSETS_UV)

        if calibration_file is not None:
            self.load_calibration(calibration_file)

    @staticmethod
    def _gray(frame: np.ndarray) -> np.ndarray:
        """Convert a BGR/BGRA/grayscale image to grayscale; reject empty or other images."""
        if frame is None or frame.size == 0:
            raise ValueError("The image is empty.")
        if frame.ndim == 2:
            return frame
        if frame.ndim == 3 and frame.shape[2] == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if frame.ndim == 3 and frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        raise ValueError("Expected a BGR, BGRA or grayscale image.")

    def _markers(self, frame: np.ndarray) -> dict[int, np.ndarray]:
        """Detect the known markers and return their 4x2 corner arrays by ID."""
        corners_list, ids, _ = self._detector.detectMarkers(self._gray(frame))
        if ids is None:
            return {}

        markers = {}
        for marker_id, corners in zip(ids.ravel(), corners_list):
            marker_id = int(marker_id)
            if marker_id in self.offsets_uv:
                # Corner order: top left, top right, bottom right, bottom left.
                markers[marker_id] = corners.reshape(4, 2).astype(np.float32)
        return markers

    @classmethod
    def _homography(cls, corners: np.ndarray) -> np.ndarray:
        """Homography from the marker's unit square to its image corners."""
        return cv2.getPerspectiveTransform(cls._UNIT_SQUARE, corners)

    @staticmethod
    def _transform_point(H: np.ndarray, xy: tuple[float, float]) -> np.ndarray:
        """Apply a homography to one 2-D point."""
        point = np.array([[[xy[0], xy[1]]]], dtype=np.float32)
        return cv2.perspectiveTransform(point, H)[0, 0].astype(np.float64)

    def detect(self, frame: np.ndarray) -> BlockPose | None:
        """Detect the block's centre and angle in an image.

        With two markers it uses their centres; with one it estimates the centre
        from the calibrated offset in the marker's local plane.

        Args:
            frame: A BGR, BGRA or grayscale image.

        Returns:
            The detection, or None if no known marker is recognised.

        Raises:
            ValueError: The image is empty or has an unsupported number of channels.
        """
        markers = self._markers(frame)
        if not markers:
            return None

        center = self._block_center(markers)
        angle_deg = self._x_axis_angle_deg(markers)

        return BlockPose(
            center_px=(int(round(center[0])), int(round(center[1]))),
            angle_deg=angle_deg,
            visible_ids=tuple(sorted(markers)),
            corners_by_id=markers,
        )

    def _block_center(self, markers: dict[int, np.ndarray]) -> np.ndarray:
        """Block centre in image pixels from the visible markers."""
        if 1 in markers and 2 in markers:
            # The markers are placed symmetrically around the block centre.
            return 0.5 * (
                markers[1].mean(axis=0).astype(np.float64)
                + markers[2].mean(axis=0).astype(np.float64)
            )
        marker_id, corners = next(iter(markers.items()))
        H = self._homography(corners)
        return self._transform_point(H, self.offsets_uv[marker_id])

    @staticmethod
    def _x_axis_angle_deg(markers: dict[int, np.ndarray]) -> float:
        """Angle [deg] of the markers' mean X axis against the image horizontal."""
        # Both markers are stuck on the block in the same orientation, so their x axes
        # can be averaged.
        directions = []
        for corners in markers.values():
            # Averaging the top and bottom edges suppresses corner-detection noise.
            vx = 0.5 * (corners[1] - corners[0] + corners[2] - corners[3])
            vx /= max(float(np.linalg.norm(vx)), 1e-9)
            directions.append(vx)
        direction = np.mean(directions, axis=0)
        return float(np.degrees(np.arctan2(direction[1], direction[0])))

    def calibrate(
        self,
        frame: np.ndarray,
        center_px: tuple[float, float] | None = None,
    ) -> tuple[float, float]:
        """Recalibrate the offsets from a photograph in which both markers are visible.

        Args:
            frame: The reference image.
            center_px: The true block centre in the image [px], given by hand; None
                uses the midpoint between the marker centres.

        Returns:
            The reference centre [px].

        Raises:
            ValueError: A marker is not visible, or @center_px is not a pair.
        """
        markers = self._markers(frame)
        if 1 not in markers or 2 not in markers:
            raise ValueError("Calibration needs both markers (ID 1 and 2).")

        if center_px is None:
            center = 0.5 * (markers[1].mean(axis=0) + markers[2].mean(axis=0))
        else:
            center = np.asarray(center_px, dtype=np.float32)
            if center.shape != (2,):
                raise ValueError("center_px must be a pair (x, y).")

        for marker_id, corners in markers.items():
            inv_H = np.linalg.inv(self._homography(corners))
            u, v = self._transform_point(inv_H, (float(center[0]), float(center[1])))
            self.offsets_uv[marker_id] = (float(u), float(v))
        return float(center[0]), float(center[1])

    def save_calibration(self, path: str | Path) -> None:
        """Write the marker offsets to a JSON file at @path."""
        content = {str(k): list(v) for k, v in self.offsets_uv.items()}
        Path(path).write_text(json.dumps(content, indent=2), encoding="utf-8")

    def load_calibration(self, path: str | Path) -> None:
        """Read the marker offsets of IDs 1 and 2 from a JSON file.

        Args:
            path: A file written by `save_calibration`.

        Raises:
            ValueError: The offset of a marker is missing or not a pair.
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for marker_id in (1, 2):
            key = str(marker_id)
            if key not in data or len(data[key]) != 2:
                raise ValueError(f"The calibration of marker ID {marker_id} is missing.")
        self.offsets_uv = {
            marker_id: (float(data[str(marker_id)][0]), float(data[str(marker_id)][1]))
            for marker_id in (1, 2)
        }

    @staticmethod
    def draw(frame: np.ndarray, pose: BlockPose | None) -> np.ndarray:
        """Draw the markers, the centre and the rotation direction into a copy of an image.

        Args:
            frame: The image (BGR, BGRA or grayscale).
            pose: The detection; None draws "Block not found".

        Returns:
            The BGR visualisation.
        """
        vis = _bgr_copy(frame)
        if pose is None:
            cv2.putText(vis, "Block not found", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            return vis

        for marker_id, corners in pose.corners_by_id.items():
            pts = np.round(corners).astype(np.int32)
            cv2.polylines(vis, [pts], True, (0, 190, 255), 3, cv2.LINE_AA)
            c = pts.mean(axis=0).astype(int)
            cv2.putText(vis, f"ID {marker_id}", tuple(c + [0, -25]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 80, 255), 2, cv2.LINE_AA)

        x, y = pose.center_px
        cv2.drawMarker(vis, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 60, 4)
        a = np.radians(pose.angle_deg)
        endpoint = (int(x + 135 * np.cos(a)), int(y + 135 * np.sin(a)))
        cv2.arrowedLine(vis, (x, y), endpoint, (0, 0, 255), 4,
                        cv2.LINE_AA, tipLength=0.2)
        cv2.putText(vis, f"Centre: ({x}, {y}) | Angle: {pose.angle_deg:+.2f} deg",
                    (30, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (10, 40, 220), 3, cv2.LINE_AA)
        cv2.putText(vis, f"Visible markers: {pose.visible_ids}",
                    (30, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                    (10, 40, 220), 2, cv2.LINE_AA)
        return vis


def _bgr_copy(frame: np.ndarray) -> np.ndarray:
    """BGR copy of a grayscale, BGRA or BGR image."""
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame.copy()


def main() -> None:
    """Detect (and optionally calibrate) the block in one image and save a visualisation."""
    parser = argparse.ArgumentParser(description="Detect the centre and rotation of the ArUco block")
    parser.add_argument("image", help="path to the image")
    parser.add_argument("--calibrate", action="store_true",
                        help="calibrate from this image (both markers must be visible)")
    parser.add_argument("--config", default=None,
                        help="JSON file with the calibration, to load or (with --calibrate) save")
    parser.add_argument("--output", default="detekce_bloku.png",
                        help="path of the image with the drawn detection")
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        parser.error(f"Cannot open the image: {args.image}")

    detector = ArucoBlockDetector(
        calibration_file=args.config if args.config and not args.calibrate else None
    )
    if args.calibrate:
        center = detector.calibrate(frame)
        print(f"Calibration centre: ({center[0]:.1f}, {center[1]:.1f})")
        if args.config:
            detector.save_calibration(args.config)
            print(f"Calibration saved: {args.config}")

    pose = detector.detect(frame)
    if pose:
        print(f"Centre: {pose.center_px}, angle: {pose.angle_deg:+.2f} deg, "
              f"visible IDs: {pose.visible_ids}")
    else:
        print("Block not found.")

    if not cv2.imwrite(args.output, detector.draw(frame, pose)):
        raise OSError(f"Could not write the file: {args.output}")
    print(f"Visualisation: {args.output}")


if __name__ == "__main__":
    main()
