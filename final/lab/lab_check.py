"""Checks at the CRS93 station that the solver's environment parameters are right.

What the solver assumes and nobody has measured on the real station yet (the
October experiments E1-E9 in docs/EXPERIMENTS.md measured the cell, the turntable
period, the motion profile, the delays, blending and the camera timing):

    dims        no robot   the model's dimensions, to check with a caliper (+-1 mm
                           is what the margins assume)
    calibrate   MOVES      the camera calibration from the hoop over a grid in the EMPTY
                           work area, placed over the whole image by the previous
                           calibration -> the JSON for run_solver --real
    timing      MOVES      a chain of small moves near q_home at speed 0.5, sent the
                           way the executor sends them (0.15 s before the previous move
                           ends): predicted vs real arrivals; again with a camera thread
                           grabbing (does a grab hold up the robot's commands?)
    turntable   no motion  perception on the spinning turntable: the orbit fit (axis,
                           offset, period vs 28.0 s, residuals), then 30 s of
                           Vojtech's camera tracker against the fit (drift, lost markers)
    fov         no motion  the camera's view of the work area: move the base around,
                           every second which markers are seen and where
    waitpose    MOVES      a run's logged waiting pose against the real puzzle: the robot
                           goes there (turntable stopped), the turntable is turned by
                           hand, every second the model's gap at the angle the camera
                           sees; measure the real gap at the closest point
    geometry    MOVES      the static geometry test: the turntable stopped, the base
                           measured, the hoop put square to the bar 30 and 15 mm before
                           its open end and 15 mm over it; at each stop the model's gaps
                           (open end -> ring, hole edge -> bar on 4 sides) to measure;
                           repeated at several turntable angles
    base        MOVES      where the camera puts the base centre: the PUZZLE REMOVED, the
                           ring flat 30 mm over the base centre the camera sees; measure
                           the ring's edge to the base's four edges and its height (with
                           one marker covered, then the other: the per-marker offsets)
    offset      MOVES      base checks at several base angles (puzzle removed, both
                           markers): is the horizontal offset a fixed one, in the world
                           or the base's frame, and its fit (plus the heights)
    hoop        MOVES      the ring's centre on the flange: the ring flat at a spot (work
                           area EMPTY), the hoop pointing four ways; the camera's ring
                           centre against the model's -> the hoop's offset in its plane
                           and the calibration's error there (--rounds: spots, 1-3)

Usage, from the repo root (on the station PC; --sim: the same against the standalone
simulator, to try the script first):

    uv run final/lab/lab_check.py dims
    uv run final/lab/lab_check.py calibrate [--sim]
    uv run final/lab/lab_check.py timing [--sim]
    uv run final/lab/lab_check.py turntable --calibration FILE [--sim]
    uv run final/lab/lab_check.py fov [--calibration FILE] [--sim]
    uv run final/lab/lab_check.py waitpose --run 20261201_172711 [--calibration FILE] [--sim]
    uv run final/lab/lab_check.py geometry [--calibration FILE] [--sim]
    uv run final/lab/lab_check.py base [--calibration FILE] [--sim]
    uv run final/lab/lab_check.py hoop [--calibration FILE] [--rounds 3] [--sim]
    uv run final/lab/lab_check.py offset [--fitted] [--calibration FILE] [--sim]

Safety (real robot): the script NEVER homes (homing is not collision checked): home
the robot by hand first and leave it in q_home; the script refuses to start
otherwise. Every motion is checked against the soft model of the table and the cell
first and asks for Enter before it starts. Keep a hand on the emergency stop.

Results: final/results/lab/<time>_<check>/ (summary.json, log.txt, images); the
calibration also as final/data/calibration/homography_<time>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as a file: final/ on the import path (its packages)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.fitted import enable_from_argv  # noqa: E402

enable_from_argv()  # --fitted: before anything reads common.cell
from common import paths  # noqa: E402

OUT = paths.LAB_RESULTS
CALIBRATION_DIR = paths.CALIBRATION_DIR
D = np.deg2rad
HOME_TOLERANCE = D(2.0)
CAL_SPEED = 0.2  # the calibration's moves (low)
TIMING_SPEED = 0.5  # the solver's speed
GUARD = 0.15  # s, the executor sends a move this long before the previous one ends
# The calibration grid. With a previous calibration (--calibration, else the newest real
# one) the points are placed by where they land in the IMAGE: CAL_NU x CAL_NV per height,
# the whole ring in view (its radius in pixels + CAL_EDGE_PX from every edge), so the
# calibration covers the whole picture (2026-12-05: the robot grid's x = 0.39 m row was
# at the image's top edge and never detected, the calibration covered x 0.485-0.58 only).
# Without one (the first calibration): the robot grid CAL_X x CAL_Y, CAL_N x CAL_N.
CAL_X = (0.42, 0.60)
CAL_Y = (-0.15, 0.15)
CAL_HEIGHTS = (0.075, 0.13, 0.19)  # m above the table
CAL_N = 3
CAL_NU, CAL_NV = 4, 4
CAL_EDGE_PX = 40
# The timing chain (offsets from q_home [deg], joints 1, 4 and 6 only: the arm stays up
# as in lab/log_motion.py): direction changes between the moves, so the robot stops
# at each, as on a planned traversal.
TIMING_CHAIN = ([12, 0, 0, 25, 0, 0], [12, 0, 0, 25, 0, 40], [-8, 0, 0, 25, 0, 40],
                [-8, 0, 0, 0, 0, 10], [0, 0, 0, 0, 0, 0])


class Log:
    """Prints a line and appends it to the check's log.txt."""

    def __init__(self, folder: Path) -> None:
        """Creates @folder and opens its log.txt for writing."""
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.file = (folder / "log.txt").open("w", encoding="utf-8")

    def __call__(self, *parts) -> None:
        """Prints the parts (joined by spaces) and writes them to the log file."""
        text = " ".join(str(p) for p in parts)
        print(text, flush=True)
        self.file.write(text + "\n")
        self.file.flush()


def confirm(args, what: str) -> None:
    """On the real robot: Enter to go on, anything else (or Ctrl+C) aborts."""
    if args.sim:
        return
    answer = input(f"\n>>> {what}\n    Enter to start, anything else to abort: ")
    if answer.strip():
        raise SystemExit("aborted")


def connect(args, log: Log):
    """The robot: the real one (at q_home, never homed here) or the simulator's."""
    from simulation.crs93_sim import CAMERA_DELAY
    if args.sim:
        from simulation.sim_process import SimProcess
        # base: the simulator cannot take the puzzle off, so its hard collisions are off
        no_puzzle = getattr(args, "check", None) in ("base", "offset")
        sim = SimProcess(port=args.port, **({"collisions": False} if no_puzzle else {}))
        robot = sim.robot
        if no_puzzle:
            log("simulator collisions OFF (the puzzle cannot be removed there)")
        robot.initialize(home=False)
        log(f"simulator: http://localhost:{args.port}")
        return robot, sim
    from ctu_crs import CRS93
    robot = CRS93()
    robot.initialize(home=False)  # never home from a script
    robot.camera_delay = CAMERA_DELAY  # ctu_crs has none (E8: 0.11 s)
    q = robot.get_q()
    off = float(np.abs(q - robot.q_home).max())
    if off > HOME_TOLERANCE:
        raise SystemExit(f"the robot is {np.rad2deg(off):.1f} deg from q_home: home it by hand "
                         f"first (this script never homes)")
    log("real robot at q_home")
    return robot, None


@contextmanager
def connected(args, log: Log):
    """connect() as a context: yields (robot, sim) and stops the simulator at the end."""
    robot, sim = connect(args, log)
    try:
        yield robot, sim
    finally:
        if sim is not None:
            sim.stop()


def free_scene():
    """The soft model with the task far away: only the table and the cell count (the
    calibration and the timing moves are made with the work area empty / the arm up)."""
    from common.contracts import TurntableModel
    from planning.soft_collision import SoftScene
    return SoftScene(TurntableModel(axis_xy=np.array([5.0, 5.0]), base_offset=np.zeros(2),
                                    base_yaw=0.0, direction=1, omega=0.0))


def path_free(scene, timing, qs) -> tuple[bool, float]:
    """Whether the moves through @qs miss the table and the cell, and the least clearance."""
    from planning.moves import check_moves
    checks, _ = check_moves(scene, lambda t: 0.0, 0.0, timing, np.array(qs),
                            np.zeros(len(qs), int))
    return not any(c.hits for c in checks), min(c.clearance for c in checks)


def timing_targets(robot) -> list[np.ndarray]:
    """The timing chain's targets: q_home plus each TIMING_CHAIN offset."""
    return [robot.q_home + D(np.array(o, float)) for o in TIMING_CHAIN]


def place_random_task(sim, seed: int) -> None:
    """Simulator: puts the task at a random placement in the work area (seeded)."""
    from common.cell import WORK_AREA_XY
    from common.placement import TaskScene
    sim.set_placement(TaskScene().random_placement(np.random.default_rng(seed), WORK_AREA_XY))


def simulated_calibration():
    """The simulator's own camera calibration (perception.turntable_model)."""
    return __import__("perception.turntable_model", fromlist=["x"]).simulated_calibration()


# --- dims ---

@dataclass
class Dimension:
    """One dimension of the model to measure: what, the model's value [m], how."""
    what: str
    model_m: float
    how: str


def marker_plane_height() -> float:
    """The model's marker plane above the table [m]."""
    from common.cell import TABLE_Z
    from common.contracts import TurntableModel
    # The model's marker plane (turntable, foam, plate, relief: placement.BASE_FOAM was set
    # from the lab's 67.0 mm), not Vojtech's MARKER_HEIGHT_ABOVE_TABLE_M (perception's).
    return float(TurntableModel(np.zeros(2), np.zeros(2), 0.0, 1).base_T(0.0)[2, 3]
                 - TABLE_Z + 0.0056)


def ring_centre_at_home() -> np.ndarray:
    """The ring's centre (the middle of its thickness) at q_home [m], robot frame."""
    from ctu_crs import CRS93
    from common.hoop_pose import ring_in_flange
    from planning.soft_collision import RING_CENTRE_Z
    kin = CRS93(tty_dev=None)
    ring = kin.fk(kin.q_home) @ ring_in_flange()
    return ring[:3, 3] + RING_CENTRE_Z * ring[:3, 2]  # hoop_center is on a face: the middle


def model_dimensions() -> list[Dimension]:
    """The model's dimensions to check, with how to measure each."""
    from common.cell import TABLE_Z
    from planning import wire
    marker_plane = marker_plane_height()
    mid = ring_centre_at_home()
    return [Dimension(*row) for row in [
        ("puzzle bar: side of the square cross-section", 2 * wire.BAR_HALF, "caliper, anywhere on the bar"),
        ("puzzle: top bar centreline above the white plate", wire.TOP_Z,
         "from the white plate (not the black marker relief) to the top bar's centre (top edge - 5 mm)"),
        ("puzzle: open end from the stem's axis (horizontal)", wire.OPEN_END_X,
         "stem centre to the top bar's open end face"),
        ("puzzle: bend radius (centreline)", wire.ARC_RADIUS, "the bend's inner radius + 5 mm"),
        ("puzzle: jog top above the white plate", wire.JOG_TOP_Z,
         "from the white plate: where the vertical run starts to bend"),
        ("puzzle: jog bottom above the white plate", wire.JOG_BOTTOM[2],
         "from the white plate: where the stem starts"),
        ("hoop: hole diameter", 2 * wire.RING_INNER_RADIUS, "caliper, inner"),
        ("hoop: ring outer diameter", 2 * wire.RING_OUTER_RADIUS, "caliper, outer"),
        ("hoop: ring thickness", wire.RING_THICKNESS, "caliper"),
        ("base: marker plane above the table", marker_plane,
         "table top to the ArUco stickers' surface"),
        ("ring centre (mid-thickness) above the table at q_home", float(mid[2] - TABLE_Z),
         "robot at q_home: tape from the table to the middle of the ring"),
        ("ring centre in front of the robot axis at q_home", float(mid[0]),
         "robot at q_home: horizontal distance robot axis -> ring centre"),
    ]]


def last_measured_dims() -> dict:
    """The last measured values (lab/lab_session.py keeps them); {} if none."""
    try:
        return json.loads(paths.MEASURED_DIMS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def cmd_dims(args, log: Log) -> dict:
    """The model's dimensions to check with a caliper / tape."""
    rows = model_dimensions()
    last = last_measured_dims()
    log("Model dimensions to check (the margins assume each right to its 1 mm rounding, "
        "sd 1/sqrt(12) mm: pass within +-1 mm):\n")
    log(f"  {'what':55s} {'model':>9s} {'measured':>9s}   how")
    for row in rows:
        m = last.get(row.what, {}).get("mm")
        measured = f"{m:7.1f} mm" if m is not None else f"{'-':>10s}"
        log(f"  {row.what:55s} {1000 * row.model_m:7.1f} mm {measured}   {row.how}")
    log("\nWrite the measured values next to these; differences > 1 mm: tell Prokop (the "
        "soft model / wire.py constants would have to change).")
    return {"rows": [{"what": r.what, "model_mm": 1000 * r.model_m, "how": r.how} for r in rows]}


# --- calibrate ---

def flat_ring_pose(robot, scene, p: np.ndarray, flange_of_ring: np.ndarray,
                   q_prev: np.ndarray) -> np.ndarray | None:
    """A free flat-ring pose with the ring's centre at @p (axis up or down, any roll):
    the one closest to @q_prev; None if there is none."""
    best = None
    for up in (1.0, -1.0):
        for roll in np.arange(-np.pi, np.pi, D(15)):
            c, s_ = np.cos(roll), np.sin(roll)
            T = np.eye(4)
            T[:3, :3] = np.diag([1.0, up, up]) @ np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
            T[:3, 3] = p
            for q in robot.ik(T @ flange_of_ring):
                if not robot.in_limits(q) or not scene.clearance(q, 0.0).free:
                    continue
                d = float(np.abs(q - q_prev).max())
                if best is None or d < best[0]:
                    best = (d, q)
    return None if best is None else best[1]


def flat_ring_poses(robot, scene, points: np.ndarray, flange_of_ring: np.ndarray,
                    log: Log) -> list[np.ndarray | None]:
    """A flat-ring pose per grid point, each the closest to the previous one (None:
    the point is skipped), each move checked against the table and the cell."""
    qs, q_prev = [], robot.q_home
    for p in points:
        q = flat_ring_pose(robot, scene, p, flange_of_ring, q_prev)
        if q is None:
            log(f"  point {np.round(1000 * p).astype(int).tolist()} mm: no free flat-ring "
                f"pose (skipped)")
            qs.append(None)
            continue
        qs.append(q)
        q_prev = q
    return qs


def locate_ring(image: np.ndarray, xyz: np.ndarray, cam, ring_fallback: bool
                ) -> tuple[np.ndarray | None, str]:
    """The ring's pixel in @image and how it was found: Vojtech's hole detector, else
    (with @ring_fallback) the blue-ring fit near the camera model's prediction."""
    from perception.hoop_detection import detect_hoop_circle  # Vojtech's (rob_crs93_v4)
    from lab.analyze_survey import find_ring
    uv, how = None, ""
    try:
        det = detect_hoop_circle(image)
        if det.center is not None:
            uv, how = np.asarray(det.center, float), "hole detector"
    except Exception as error:  # noqa: BLE001 - report, try the other detector
        how = f"hole detector failed ({type(error).__name__})"
    if uv is None:  # the fallback: less accurate (in the simulator 2-13 px off)
        try:
            uv_fit, _ = find_ring(image, cam.project(xyz))
            if ring_fallback:
                uv, how = uv_fit, "blue-ring fit"
            else:
                how += (f"; the blue-ring fit found it at ({uv_fit[0]:.1f}, "
                        f"{uv_fit[1]:.1f}) px, not used (--ring-fallback to use it)")
        except Exception as error:  # noqa: BLE001
            how += f"; ring fit failed ({type(error).__name__})"
    return uv, how


def record_grid(robot, hom, qs: list, to_ring: np.ndarray, args, log: Log) -> int:
    """Visits the grid poses, records the ring's pixel and centre at each into @hom;
    returns the number of points recorded."""
    import cv2
    # locate_ring's detectors, imported here so that a missing one fails before the arm moves
    from perception.hoop_detection import detect_hoop_circle  # noqa: F401
    from lab.analyze_survey import find_ring  # noqa: F401
    from simulation.camera import Camera
    cam = Camera()
    recorded = 0
    for i, q in enumerate(qs):
        if q is None:
            continue
        robot.move_to_q(q)
        robot.wait_for_motion_stop()
        time.sleep(0.5)  # the arm settles; the image is ~0.11 s old when it returns
        q_meas = robot.get_q()
        xyz = (robot.fk(q_meas) @ to_ring)[:3, 3]
        image = robot.grab_image()
        if image is None:
            log(f"  point {i:2d}: the camera returned no image (skipped)")
            continue
        cv2.imwrite(str(log.folder / f"point_{i:02d}.png"), image)
        uv, how = locate_ring(image, xyz, cam, args.ring_fallback)
        if uv is None:
            log(f"  point {i:2d}: ring NOT found by the hole detector ({how})")
            continue
        hom.record(i, (float(uv[0]), float(uv[1])), tuple(float(x) for x in xyz))
        recorded += 1
        log(f"  point {i:2d}: ring at ({uv[0]:.1f}, {uv[1]:.1f}) px ({how}), centre "
            f"{np.round(1000 * xyz, 1).tolist()} mm; the camera model predicts "
            f"{np.round(cam.project(xyz), 1).tolist()} px")
    return recorded


def save_calibration(hom, recorded: int, args, log: Log) -> dict:
    """Fits the homography (RANSAC, a quarter held out), validates and saves it."""
    hom.calculate(validation_fraction=0.25)
    fit = dict(hom.fit_info)
    val = hom.validate()  # on the held-out points (independent)
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    path = CALIBRATION_DIR / f"homography_{datetime.now():%Y%m%d_%H%M%S}{'_sim' if args.sim else ''}.json"
    hom.save(path)
    log(f"\ncalibration from {recorded} points: {fit.get('inlier_count')} inliers, rejected "
        f"(RANSAC) {fit.get('rejected_ids')}; on {fit.get('validation_count')} held-out "
        f"points: {val.get('pixel_rmse', float('nan')):.2f} px RMS, "
        f"{val.get('xy_rmse_mm', float('nan')):.2f} mm RMS in the table plane\n"
        f"model: {fit.get('model')}; camera model: {fit.get('camera_model')}\n"
        f"saved: {path}\nuse it: uv run final/run_solver.py --real --calibration {path}")
    return {"recorded": recorded, "fit": fit, "validation": val, "path": str(path)}


def image_grid_points(prev, image_size: tuple[int, int], log: Log) -> np.ndarray:
    """Calibration points placed by where they land in the image of @prev (a calibration):
    CAL_NU x CAL_NV per height in CAL_HEIGHTS, the ring whole in view, snake order."""
    from common.cell import TABLE_Z
    from planning.wire import RING_OUTER_RADIUS
    w, h = image_size
    points = []
    for level, height in enumerate(CAL_HEIGHTS):
        z = TABLE_Z + height
        c = np.array(prev.pixel_to_robot(w / 2, h / 2, z))
        scale = np.linalg.norm(np.subtract(prev.robot_to_pixel(c[0] + 0.001, c[1], z),
                                           prev.robot_to_pixel(c[0], c[1], z)))  # px per mm
        edge = 1000 * RING_OUTER_RADIUS * scale + CAL_EDGE_PX
        us = np.linspace(edge, w - edge, CAL_NU)
        vs = np.linspace(edge, h - edge, CAL_NV)
        for row, v in enumerate(vs):
            for u in (us if (row + level) % 2 == 0 else us[::-1]):
                points.append([*prev.pixel_to_robot(u, v, z), z])
        log(f"  height {1000 * height:.0f} mm: {CAL_NU} x {CAL_NV} points over the image "
            f"(ring {1000 * RING_OUTER_RADIUS * scale:.0f} px in radius, margin {edge:.0f} px)")
    return np.array(points)


def cmd_calibrate(args, log: Log) -> dict:
    """The camera calibration from the hoop's centre over a grid: the ring held flat (its
    axis vertical, the camera looks at it from above), the centre from the forward
    kinematics of the measured joints, the pixel from the ring's detection."""
    from common.cell import TABLE_Z
    from perception.homography import Homography
    from common.hoop_pose import ring_in_flange
    from execution.timing import RobotTiming
    with connected(args, log) as (robot, sim):
        if sim is not None:  # the simulator always has the task: park it out of the way
            from common.placement import Placement
            sim.set_placement(Placement(np.array([-0.40, 0.0]), np.zeros(2), 0.0))
            prev = simulated_calibration()
        else:
            confirm(args, "Remove the turntable, the base and the puzzle from the work area "
                          "(the hoop goes down to 75 mm above the table).")
            prev_path = args.calibration or newest_calibration(required=False)
            prev = None if prev_path is None else Homography.load(prev_path)
            log(f"points placed with: {prev_path or 'nothing (the robot grid)'}")
        image = robot.grab_image()
        if image is None:
            raise SystemExit("the camera returned no image")
        image_size = (int(image.shape[1]), int(image.shape[0]))
        timing = RobotTiming(robot, CAL_SPEED)
        scene = free_scene()
        to_ring = ring_in_flange()
        hom = Homography(x_range_m=CAL_X, y_range_m=CAL_Y, z_levels_m=CAL_HEIGHTS,
                         table_z_m=TABLE_Z, nx=CAL_N, ny=CAL_N, image_size=image_size)
        if prev is not None:
            hom.set_points(image_grid_points(prev, image_size, log))
        points = np.asarray(hom.points)
        qs = flat_ring_poses(robot, scene, points, np.linalg.inv(to_ring), log)
        route = [robot.q_home] + [q for q in qs if q is not None] + [robot.q_home]
        ok, least = path_free(scene, timing, route)
        log(f"{sum(q is not None for q in qs)} of {len(points)} grid points reachable; the route "
            f"q_home -> points -> q_home is {'free' if ok else 'NOT free'} of the table and the "
            f"cell (least soft clearance {1000 * least:.0f} mm)")
        if not ok:
            raise SystemExit("the calibration route collides in the soft model: not moving")
        confirm(args, f"The hoop visits {len(route) - 2} points at speed {CAL_SPEED} and "
                      f"returns to q_home.")
        robot.set_speed_relative(CAL_SPEED)
        recorded = record_grid(robot, hom, qs, to_ring, args, log)
        robot.move_to_q(robot.q_home)
        robot.wait_for_motion_stop()
        if recorded < 8:
            raise SystemExit(f"only {recorded} points recorded: not enough for a calibration")
        return save_calibration(hom, recorded, args, log)


# --- hoop: the ring's centre on the flange, seen by the camera from four headings ---
# The ring held flat at one spot, the hoop pointing four ways about the vertical
# (HOOP_HEADINGS from the first); at each the camera's ring centre against the model's
# (fk @ ring_in_flange). camera - model = c + a * (unit from the tool axis out to the
# ring) + b * (that turned +90 deg): c is the calibration's error at the spot (the same
# for every heading), (a, b) the ring's offset from the model in the hoop's own plane
# (a: further out along the handle, b: sideways). Repeated at HOOP_SPOTS (image fractions).
HOOP_HEADINGS = (0.0, 90.0, 180.0, 270.0, 0.0)  # deg; the last repeats the first
HOOP_HEIGHT = 0.13  # m above the table
HOOP_SPOTS = ((0.5, 0.5), (0.3, 0.35), (0.7, 0.65))  # (u, v) as fractions of the image
HOOP_IMAGES = 3


def hoop_heading(T_flange: np.ndarray, to_ring: np.ndarray) -> np.ndarray:
    """Horizontal unit vector from the tool axis out to the ring centre."""
    ring = (T_flange @ to_ring)[:2, 3]
    d = ring - T_flange[:2, 3]
    return d / np.linalg.norm(d)


def flat_ring_heading(robot, scene, p: np.ndarray, flange_of_ring: np.ndarray,
                      heading: np.ndarray, q_prev: np.ndarray) -> np.ndarray | None:
    """A free flat-ring pose with the ring's centre at @p and the hoop pointing as close
    to @heading as the 5 deg roll steps allow (then the IK closest to @q_prev)."""
    to_ring = np.linalg.inv(flange_of_ring)
    best = None
    for up in (1.0, -1.0):
        for roll in np.arange(-np.pi, np.pi, D(5)):
            c, s_ = np.cos(roll), np.sin(roll)
            T = np.eye(4)
            T[:3, :3] = np.diag([1.0, up, up]) @ np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
            T[:3, 3] = p
            for q in robot.ik(T @ flange_of_ring):
                if not robot.in_limits(q) or not scene.clearance(q, 0.0).free:
                    continue
                miss = float(np.arccos(np.clip(hoop_heading(robot.fk(q), to_ring) @ heading,
                                               -1, 1)))
                key = (round(np.rad2deg(miss) / 5), float(np.abs(q - q_prev).max()))
                if best is None or key < best[0]:
                    best = (key, q)
    return None if best is None or best[0][0] > 1 else best[1]


def ring_seen(robot, cal, to_ring, args, log, folder_name: str):
    """The ring's centre from the camera (HOOP_IMAGES images, median) and from the model
    at the current pose [m, robot xy]; None if it is not seen."""
    import cv2
    from simulation.camera import Camera
    cam = Camera()
    q = robot.get_q()
    xyz = (robot.fk(q) @ to_ring)[:3, 3]
    uvs = []
    for k in range(HOOP_IMAGES):
        image = robot.grab_image()
        if image is None:
            continue
        if k == 0:
            cv2.imwrite(str(log.folder / f"{folder_name}.png"), image)
        uv, how = locate_ring(image, xyz, cam, args.ring_fallback)
        if uv is not None:
            uvs.append(uv)
    if not uvs:
        log("    ring NOT seen")
        return None
    uv = np.median(uvs, axis=0)
    return q, xyz, uv, np.array(cal.pixel_to_robot(uv[0], uv[1], xyz[2]))


def fit_hoop_offset(rows: list) -> dict | None:
    """camera - model = c + a * out + b * side over the headings: c, a, b [mm]."""
    if len(rows) < 3:
        return None
    A, y = [], []
    for r in rows:
        out = np.array(r["out"])
        side = np.array([-out[1], out[0]])
        for k in range(2):
            A.append([k == 0, k == 1, out[k], side[k]])
            y.append(r["diff_mm"][k])
    A, y = np.array(A, float), np.array(y)
    p, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = A @ p - y
    return {"camera_mm": p[:2].tolist(), "out_mm": float(p[2]), "side_mm": float(p[3]),
            "residual_rms_mm": float(np.sqrt(np.mean(res ** 2)))}


def cmd_hoop(args, log: Log) -> dict:
    """The ring's centre on the flange from the camera at four headings (see above)."""
    from common.cell import TABLE_Z
    from common.hoop_pose import ring_in_flange
    from execution.timing import RobotTiming
    from perception.homography import Homography
    spots = []
    with connected(args, log) as (robot, sim):
        if sim is not None:
            from common.placement import Placement
            sim.set_placement(Placement(np.array([-0.40, 0.0]), np.zeros(2), 0.0))
            cal = simulated_calibration()
        else:
            confirm(args, "Remove the turntable, the base and the puzzle from the work area.")
            path = args.calibration or newest_calibration()
            log(f"calibration: {path}")
            cal = Homography.load(path)
        image = robot.grab_image()
        if image is None:
            raise SystemExit("the camera returned no image")
        h_px, w_px = image.shape[:2]
        to_ring = ring_in_flange()
        flange_of_ring = np.linalg.inv(to_ring)
        scene = free_scene()
        timing = RobotTiming(robot, CAL_SPEED)
        z = TABLE_Z + HOOP_HEIGHT
        for n, (fu, fv) in enumerate(HOOP_SPOTS[:max(1, args.rounds)], 1):
            p = np.array([*cal.pixel_to_robot(fu * w_px, fv * h_px, z), z])
            log(f"\n=== spot {n}: the ring centre at {np.round(1000 * p).astype(int).tolist()} mm "
                f"(image {fu:.0%}, {fv:.0%}) ===")
            first = flat_ring_pose(robot, scene, p, flange_of_ring, robot.q_home)
            if first is None:
                log("no free flat-ring pose here (skipped)")
                continue
            h0 = hoop_heading(robot.fk(first), to_ring)
            qs, q_prev = [], first
            for deg in HOOP_HEADINGS:
                a = D(deg)
                want = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ h0
                q = flat_ring_heading(robot, scene, p, flange_of_ring, want, q_prev)
                qs.append(q)
                if q is not None:
                    q_prev = q
            if any(q is None for q in qs):
                log("not every heading reachable here: "
                    + ", ".join(f"{d:.0f}: {'ok' if q is not None else 'NO'}"
                                for d, q in zip(HOOP_HEADINGS, qs)))
            todo = [(d, q) for d, q in zip(HOOP_HEADINGS, qs) if q is not None]
            route = [robot.q_home] + [q for _, q in todo] + [robot.q_home]
            ok, least = path_free(scene, timing, route)
            if not ok:
                log("the route collides in the soft model (skipped)")
                continue
            confirm(args, f"The ring flat at {HOOP_HEIGHT * 1000:.0f} mm above the table, the hoop "
                          f"pointing {len(todo)} ways in turn (speed {CAL_SPEED}; least soft "
                          f"clearance {1000 * least:.0f} mm), then back to q_home.")
            robot.set_speed_relative(CAL_SPEED)
            rows = []
            for k, (deg, q) in enumerate(todo):
                robot.move_to_q(q)
                robot.wait_for_motion_stop()
                time.sleep(0.5)
                seen = ring_seen(robot, cal, to_ring, args, log, f"spot{n}_heading{k}")
                if seen is None:
                    continue
                q_meas, xyz, uv, xy_cam = seen
                out = hoop_heading(robot.fk(q_meas), to_ring)
                diff = 1000 * (xy_cam - xyz[:2])
                rows.append({"heading_deg": deg, "out": out.tolist(), "q_deg": np.rad2deg(q_meas).tolist(),
                             "model_xyz_mm": (1000 * xyz).tolist(), "pixel_uv": uv.tolist(),
                             "camera_xy_mm": (1000 * xy_cam).tolist(), "diff_mm": diff.tolist()})
                log(f"  heading {deg:5.0f} deg (hoop points "
                    f"{np.rad2deg(np.arctan2(out[1], out[0])):+.0f} deg in the world): camera - "
                    f"model ({diff[0]:+.1f}, {diff[1]:+.1f}) mm at ({uv[0]:.0f}, {uv[1]:.0f}) px")
            robot.move_to_q(robot.q_home)
            robot.wait_for_motion_stop()
            fit = fit_hoop_offset(rows)
            if fit is not None:
                c = fit["camera_mm"]
                log(f"  fit: the calibration here ({c[0]:+.1f}, {c[1]:+.1f}) mm; the ring "
                    f"{fit['out_mm']:+.1f} mm further OUT along the hoop than the model, "
                    f"{fit['side_mm']:+.1f} mm sideways (+: counterclockwise seen from above); "
                    f"residual {fit['residual_rms_mm']:.1f} mm RMS")
            if len(rows) >= 2 and rows[0]["heading_deg"] == rows[-1]["heading_deg"]:
                rep = np.subtract(rows[-1]["diff_mm"], rows[0]["diff_mm"])
                log(f"  repeat of the first heading: {np.linalg.norm(rep):.1f} mm apart")
            spots.append({"target_mm": (1000 * p).tolist(), "rows": rows, "fit": fit})
    fits = [s["fit"] for s in spots if s["fit"]]
    if fits:
        log("\n=== summary ===")
        for s in spots:
            if s["fit"]:
                f = s["fit"]
                log(f"  spot {np.round(s['target_mm']).astype(int).tolist()} mm: ring out "
                    f"{f['out_mm']:+.1f}, side {f['side_mm']:+.1f}; calibration "
                    f"({f['camera_mm'][0]:+.1f}, {f['camera_mm'][1]:+.1f}) mm; residual "
                    f"{f['residual_rms_mm']:.1f}")
        log("  the same ring offset at every spot: the hoop model (HOOP_MOUNT) is off by it; "
            "near zero: the hoop is as modelled and what remains is the calibration")
    return {"spots": spots}


# --- timing ---

@dataclass
class ChainRecord:
    """What a run of the timing chain recorded: get_q samples and move_to_q calls."""
    samples: list = field(default_factory=list)  # (t at the middle of the get_q round trip, q)
    calls: list = field(default_factory=list)  # (send time, move_to_q duration)

    def sample(self, robot) -> None:
        """Polls get_q once and records it."""
        a = time.monotonic()
        q = robot.get_q()
        self.samples.append((0.5 * (a + time.monotonic()), q))

    def call_times(self) -> list[float]:
        """The send times of the moves so far."""
        return [c[0] for c in self.calls]


def start_grabber(robot, stop: threading.Event, grabs: list) -> threading.Thread:
    """Opens the camera and starts a thread grabbing until @stop (durations into @grabs)."""
    def grabber():
        """Grabs images until stopped, recording each grab's duration."""
        while not stop.is_set():
            t0 = time.monotonic()
            robot.grab_image()
            grabs.append(time.monotonic() - t0)
    robot.grab_image()  # the first grab opens the camera (seconds on the real one)
    thread = threading.Thread(target=grabber, daemon=True)
    thread.start()
    time.sleep(1.0)
    return thread


def send_chain(robot, timing, targets: list, q_start: np.ndarray, rec: ChainRecord) -> float:
    """Sends @targets like the executor (each GUARD before the previous predicted end,
    get_q polled meanwhile); returns the last move's predicted end."""
    prev_end = None
    for q in targets:
        if prev_end is not None:  # poll until it is time to send (as the executor does)
            while time.monotonic() < prev_end - timing.command_delay - GUARD:
                rec.sample(robot)
        t_send = time.monotonic()
        robot.move_to_q(q)
        rec.calls.append((t_send, time.monotonic() - t_send))
        prev_end = timing.schedule(q_start, targets[:len(rec.calls)],
                                   call_times=rec.call_times())[0][-1]
    return prev_end


def lateness_rows(moves: list, rec: ChainRecord) -> list[dict]:
    """Per move: how late the real move is against the model (the arrival error)."""
    ts = np.array([t for t, _ in rec.samples])
    qq = np.array([q for _, q in rec.samples])
    period = float(np.median(np.diff(ts))) if len(ts) > 1 else float("nan")
    # Every sample inside a move: its progress along the move -> the time the model
    # predicts for it; the median of (sample time - predicted time) = how late the
    # real move is (the arrival error).
    rows = []
    for k, m in enumerate(moves):
        dq = m.q_to - m.q_from
        s_ = (qq - m.q_from) @ dq / float(dq @ dq)
        win = (ts > m.t0 - 0.3) & (ts < m.t_end + 0.3) & (s_ > 0.03) & (s_ < 0.97)
        late = [t - m.time_at(float(x)) for t, x in zip(ts[win], s_[win])]
        rows.append({"move": k + 1, "move_to_q_s": rec.calls[k][1] if k < len(rec.calls) else 0.0,
                     "predicted_end": m.t_end,
                     "error_s": float(np.median(late)) if late else float("nan"),
                     "error_spread_s": float(np.std(late)) if late else float("nan"),
                     "samples": len(late), "sample_period_s": period})
    return rows


def run_chain(robot, timing, camera_thread: bool, log: Log) -> list[dict]:
    """The chain sent like the executor (each move GUARD before the previous predicted
    end); get_q polled in the same thread; optionally a camera thread grabbing."""
    stop = threading.Event()
    grabs = []
    thread = start_grabber(robot, stop, grabs) if camera_thread else None
    targets = timing_targets(robot)
    rec = ChainRecord()
    q_start = robot.get_q()
    prev_end = send_chain(robot, timing, targets, q_start, rec)
    while robot.in_motion() or time.monotonic() < prev_end + 0.5:
        rec.sample(robot)
    stop.set()
    if thread is not None:
        thread.join(timeout=2.0)
    _, moves = timing.schedule(q_start, targets, call_times=rec.call_times())
    rows = lateness_rows(moves, rec)
    if grabs:
        rows.append({"grab_s_median": float(np.median(grabs)), "grabs": len(grabs)})
    return rows


def log_timing_run(label: str, rows: list[dict], log: Log) -> None:
    """Logs one run of the chain: each move's lateness, the camera, the summary."""
    moves = [r for r in rows if "move" in r]
    log(f"\n{label} (get_q every {1000 * moves[0]['sample_period_s']:.0f} ms; the "
        f"lateness fitted over each whole move):")
    for r in moves:
        log(f"  move {r['move']}: move_to_q {1000 * r['move_to_q_s']:4.0f} ms, arrived "
            f"{1000 * r['error_s']:+5.0f} ms against the prediction (sd "
            f"{1000 * r['error_spread_s']:.0f} ms over {r['samples']} samples)")
    for r in rows:
        if "grabs" in r:
            log(f"  camera: {r['grabs']} grabs, {1000 * r['grab_s_median']:.0f} ms each")
    errs = np.array([r["error_s"] for r in moves])
    log(f"  -> arrival error median {1000 * np.nanmedian(errs):+.0f} ms, worst "
        f"{1000 * np.nanmax(np.abs(errs)):.0f} ms (the solver assumes ~0; the "
        f"simulator: +10 ms, sd 2 ms, without the camera)")


def cmd_timing(args, log: Log) -> dict:
    """The timing chain without and with a camera thread: real vs predicted arrivals."""
    from execution.timing import RobotTiming
    with connected(args, log) as (robot, sim):
        timing = RobotTiming(robot, TIMING_SPEED)
        scene = free_scene()
        chain = [robot.q_home] + timing_targets(robot)
        ok, least = path_free(scene, timing, chain)
        log(f"the chain ({len(TIMING_CHAIN)} moves, joints 1/4/6, at most 12 deg on joint 1) is "
            f"{'free' if ok else 'NOT free'} of the table and the cell ({1000 * least:.0f} mm)")
        if not ok:
            raise SystemExit("the timing chain collides in the soft model: not moving")
        out = {}
        for camera_thread in (False, True):
            label = "with a camera thread grabbing" if camera_thread else "without the camera"
            confirm(args, f"Timing chain {label}: {len(TIMING_CHAIN)} small moves near q_home "
                          f"at speed {TIMING_SPEED}, back to q_home.")
            robot.set_speed_relative(TIMING_SPEED)
            rows = run_chain(robot, timing, camera_thread, log)
            log_timing_run(label, rows, log)
            out["camera" if camera_thread else "plain"] = rows
            time.sleep(1.0)
        return out


# --- turntable ---

@dataclass
class TrackerRun:
    """The camera tracker against the orbit fit: drift samples, losses, measurement ages."""
    drift: list = field(default_factory=list)  # (time, tracker - fit [rad])
    lost: int = 0
    ages: list = field(default_factory=list)


def turntable_calibration(args, sim):
    """The calibration for the turntable check; on the simulator also sets up the
    spinning task, on the real robot asks for the set-up."""
    from perception.homography import Homography
    if sim is not None:
        from common.contracts import OMEGA
        place_random_task(sim, 3)
        sim.set_spin(OMEGA)
        return simulated_calibration()
    if args.calibration is None:
        raise SystemExit("--calibration FILE needed (from: lab_check.py calibrate)")
    calibration = Homography.load(args.calibration)
    confirm(args, "The turntable spinning, the base with the puzzle on it, in the "
                  "camera's view. Nothing moves the robot.")
    return calibration


def detect_base_series(robot, detector, calibration, n_images: int, log: Log) -> list:
    """The base measured in @n_images images, one a second (those with markers)."""
    from perception.turntable_orbit import MARKER_HEIGHT_ABOVE_TABLE_M, capture_series, measure_base
    marker_z = calibration.table_z_m + MARKER_HEIGHT_ABOVE_TABLE_M
    found = []
    for t, image in capture_series(robot.grab_image, n_images, 1.0, robot.camera_delay):
        m = measure_base(image, t, detector, calibration, marker_z)
        log(f"  image at {t:.2f}: " + ("no markers" if m is None else
            f"{m.n_markers} marker(s), base ({1000 * m.xy[0]:.1f}, {1000 * m.xy[1]:.1f}) mm, "
            f"yaw {np.rad2deg(m.yaw):+.1f} deg"))
        if m is not None:
            found.append(m)
    return found


def log_orbit_fit(fit, n_found: int, log: Log) -> None:
    """Logs the orbit fit: axis, offset, period, direction, residuals."""
    model = fit.model
    log(f"\norbit fit from {n_found} images: axis ({1000 * model.axis_xy[0]:.1f}, "
        f"{1000 * model.axis_xy[1]:.1f}) mm, offset {1000 * fit.radius_m:.1f} mm, period "
        f"{fit.period_s:.2f} s (E3 stopwatch: 28.00 s), direction {model.direction:+d}; "
        f"residuals {1000 * fit.xy_rmse_m:.2f} mm, {np.rad2deg(fit.yaw_rmse_rad):.2f} deg")


def track_against_fit(cam, model, seconds: float) -> TrackerRun:
    """Polls the running camera tracker every 0.5 s for @seconds: its angle minus the fit's."""
    run = TrackerRun()
    if not cam.wait_ready(timeout=15.0):
        raise SystemExit("the camera tracker did not confirm the rotation in 15 s")
    t_end = time.monotonic() + seconds
    was_lost = False
    while time.monotonic() < t_end:
        now = time.monotonic()
        e = cam.estimate()
        age = now - e.t
        run.ages.append(age)
        if age > 1.0 and not was_lost:
            run.lost += 1
        was_lost = age > 1.0
        d = np.arctan2(np.sin(e.predict(now)[0] - model.theta_at(now)),
                       np.cos(e.predict(now)[0] - model.theta_at(now)))
        run.drift.append((now, float(d)))
        time.sleep(0.5)
    return run


def cmd_turntable(args, log: Log) -> dict:
    """The orbit fit on the spinning turntable, then the camera tracker against it."""
    from perception.aruco_block_detector import ArucoBlockDetector
    from perception.turntable_orbit import fit_orbit
    from perception.advanced_aruco import AdvancedArucoFinder
    from perception.camera_phase_tracker import CameraPhaseTracker
    with connected(args, log) as (robot, sim):
        calibration = turntable_calibration(args, sim)
        detector = ArucoBlockDetector()
        found = detect_base_series(robot, detector, calibration, args.images, log)
        if len(found) < 4:
            raise SystemExit(f"only {len(found)} detections: the base is not in view")
        fit = fit_orbit(found)
        model = fit.model
        log_orbit_fit(fit, len(found), log)
        log(f"\ncamera tracker for {args.track:.0f} s against the fit (Vojtech's "
            f"CameraPhaseTracker; the drift = how far the fit alone would be off):")
        cam = CameraPhaseTracker(AdvancedArucoFinder(detector, calibration, model),
                                 robot.grab_image, robot.camera_delay)
        with cam:
            run = track_against_fit(cam, model, args.track)
        d = np.rad2deg([x for _, x in run.drift])
        log(f"  tracker - fit: {d[0]:+.2f} deg at the start, {d[-1]:+.2f} deg after "
            f"{args.track:.0f} s (the fit's speed error, about {abs(d[-1] - d[0]) / args.track:.3f}"
            f" deg/s); markers lost {run.lost} time(s); the latest measurement at most "
            f"{max(run.ages):.2f} s old")
        return {"detections": len(found), "axis_mm": (1000 * model.axis_xy).tolist(),
                "offset_mm": 1000 * fit.radius_m, "period_s": fit.period_s,
                "direction": model.direction, "xy_rmse_mm": 1000 * fit.xy_rmse_m,
                "yaw_rmse_deg": float(np.rad2deg(fit.yaw_rmse_rad)),
                "tracker_minus_fit_deg": [float(x) for x in d], "lost": run.lost}


# --- fov ---

def fov_calibration(args, sim):
    """The calibration for the fov check (None: markers only); the simulator's task is
    placed at random."""
    from perception.homography import Homography
    if sim is not None:
        place_random_task(sim, 0)
        return simulated_calibration()
    if args.calibration is not None:
        return Homography.load(args.calibration)
    return None


def describe_markers(image, t: float, robot, detector, calibration) -> tuple[dict, str]:
    """The markers in @image (and the base's position, with a calibration): the
    sample's row and its text."""
    from perception.turntable_orbit import MARKER_HEIGHT_ABOVE_TABLE_M, measure_base
    pose = detector.detect(image)
    text = "no markers"
    row = {"t": t, "markers": 0}
    if pose is not None:
        row["markers"] = len(pose.visible_ids)
        text = f"markers {sorted(pose.visible_ids)}"
        if calibration is not None:
            m = measure_base(image, t - robot.camera_delay, detector, calibration,
                             calibration.table_z_m + MARKER_HEIGHT_ABOVE_TABLE_M)
            if m is not None:
                row.update(x_mm=1000 * m.xy[0], y_mm=1000 * m.xy[1])
                text += f", base at ({1000 * m.xy[0]:.0f}, {1000 * m.xy[1]:.0f}) mm"
    return row, text


def cmd_fov(args, log: Log) -> dict:
    """Every second: the markers the camera sees and where the base is (Ctrl+C ends)."""
    from perception.aruco_block_detector import ArucoBlockDetector
    with connected(args, log) as (robot, sim):
        calibration = fov_calibration(args, sim)
        detector = ArucoBlockDetector()
        log("every second: the markers seen (move the base to the work area's corners and "
            "edges; Ctrl+C to stop)")
        rows = []
        n = args.images if args.sim else 10 ** 9
        try:
            for _ in range(n):
                t = time.monotonic()
                image = robot.grab_image()
                if image is None:
                    log(f"  {datetime.now():%H:%M:%S}: the camera returned no image")
                    time.sleep(1.0)
                    continue
                row, text = describe_markers(image, t, robot, detector, calibration)
                log(f"  {datetime.now():%H:%M:%S}: {text}")
                rows.append(row)
                time.sleep(max(0.0, 1.0 - (time.monotonic() - t)))
        except KeyboardInterrupt:
            pass
        return {"samples": rows}


# --- waitpose ---
# A run's waiting pose against the real puzzle (lab 2026-12-01: the open end hit the
# hoop's side in a waiting pose the soft model gave 16.6 mm against the whole swept
# volume, so the geometry is off somewhere). The robot goes to the logged waiting pose
# along the run's kind of approach (planning.approach, clear of the swept volume) with
# the turntable STOPPED; the operator then turns the turntable by hand; every second the
# camera gives the turntable's angle, and the check prints the model's gap of the
# waiting pose at that angle (no margins) for comparison with a caliper / feeler gauge.

WAIT_SPEED = 0.2  # the moves to the waiting pose and back (low)
WAIT_TABLE_STEP = 15.0  # deg, the gap table printed first


def load_run(run: str) -> tuple[Path, dict]:
    """A run_solver folder (a path, or a name under results/runs) and its summary.json."""
    folder = Path(run)
    if not folder.exists():
        folder = paths.RUNS / run
    path = folder / "summary.json"
    if not path.exists():
        raise SystemExit(f"no summary.json in {folder}")
    return folder, json.loads(path.read_text(encoding="utf-8"))


def run_waiting(summary: dict):
    """The run's fitted model, its waiting pose [rad], start angle [rad], entry [m] and
    hoop-puzzle margin [m]."""
    from common.contracts import TurntableModel
    m = summary["phases"]["Phase 1: turntable model"]["model"]
    p2 = summary["phases"]["Phase 2: plan"]
    plan = p2["plan"]
    if "q_wait_deg" not in plan:
        raise SystemExit("this run has no waiting pose in its summary (runs from b9c7295 on)")
    model = TurntableModel(axis_xy=np.array(m["axis_xy"]), base_offset=np.array(m["base_offset"]),
                           base_yaw=float(m["base_yaw"]), direction=int(m["direction"]),
                           omega=float(m["omega"]))
    margin = p2.get("margins", {}).get("hoop_puzzle_mm", 3.0) / 1000
    return (model, D(np.array(plan["q_wait_deg"], float)), float(plan["theta_start"]),
            float(plan["entry_mm"]) / 1000, margin)


def theta_from_base(model, xy: np.ndarray, yaw: float) -> tuple[float, float]:
    """The turntable angle at which the model's base has the measured yaw (0.1 deg), and
    how far the measured base is from the model's base there [m] (the placement check)."""
    grid = np.deg2rad(np.arange(0.0, 360.0, 0.1))
    yaws = np.array([np.arctan2(T[1, 0], T[0, 0]) for T in map(model.base_T, grid)])
    k = int(np.argmin(np.abs(np.angle(np.exp(1j * (yaws - yaw))))))
    return float(grid[k]), float(np.linalg.norm(model.base_T(grid[k])[:2, 3] - xy))


def relative_deg(model, theta: float, theta_start: float) -> float:
    """How far the turntable is before (+) its start angle, in its turning direction [deg]."""
    return float(np.rad2deg(((theta_start - theta) * model.direction) % (2 * np.pi)))


def wait_gap_table(scene, model, q: np.ndarray, theta_start: float, log: Log) -> None:
    """The model's gap of the waiting pose at every WAIT_TABLE_STEP before the start."""
    log(f"\nthe model's gap of the waiting pose (no margins; degrees of turn before the "
        f"start angle {np.rad2deg(theta_start):+.1f} deg):")
    rows = []
    for back in np.arange(0.0, 360.0, WAIT_TABLE_STEP):
        c = scene.clearance(q, theta_start - model.direction * np.deg2rad(back))
        rows.append((c.distance, back))
        log(f"  {back:5.0f} deg before: {1000 * c.distance:6.1f} mm  ({c.pair[0]} vs {c.pair[1]})")
    d, back = min(rows)
    log(f"  -> closest {1000 * d:.1f} mm at {back:.0f} deg before the start: turn the "
        f"turntable there by hand and measure the real gap")


def waitpose_setup(args, sim, model, theta_start: float, summary: dict):
    """The calibration; on the simulator the run's placement, the turntable half a turn
    away from the start angle, standing."""
    from perception.homography import Homography
    if sim is not None:
        from common.placement import Placement
        sim.set_placement(Placement(np.array(model.axis_xy), np.array(model.base_offset),
                                    model.base_yaw))
        sim.set_turntable(theta_start + np.pi, 0.0)
        return simulated_calibration()
    cal = args.calibration or summary.get("args", {}).get("calibration")
    if not cal:
        raise SystemExit("--calibration FILE needed (the run names none)")
    cal = Path(cal)
    if not cal.exists():
        cal = paths.ROOT.parent / cal  # the run's path, relative to the repo root
    return Homography.load(cal)


def move_along(robot, qs: list, log: Log) -> None:
    """Moves through @qs one by one, each to a standstill."""
    for q in qs:
        robot.move_to_q(q)
        robot.wait_for_motion_stop()
    log(f"  at {np.rad2deg(robot.get_q()).round(1).tolist()} deg")


def watch_wait_gap(robot, sim, model, scene, q, theta_start, calibration, args, log) -> list:
    """Every second: the turntable's angle from the base markers, the model's gap of the
    waiting pose there, and how far the base is from the run's model (Ctrl+C ends)."""
    from perception.aruco_block_detector import ArucoBlockDetector
    from perception.turntable_orbit import MARKER_HEIGHT_ABOVE_TABLE_M, measure_base
    detector = ArucoBlockDetector()
    marker_z = calibration.table_z_m + MARKER_HEIGHT_ABOVE_TABLE_M
    rows = []
    n = args.images if args.sim else 10 ** 9
    try:
        for _ in range(n):
            t0 = time.monotonic()
            image = robot.grab_image()
            t = time.monotonic() - robot.camera_delay
            m = None if image is None else measure_base(image, t, detector, calibration, marker_z)
            if m is None:
                log(f"  {datetime.now():%H:%M:%S}: no markers")
            else:
                theta, off = theta_from_base(model, m.xy, m.yaw)
                c = scene.clearance(q, theta)
                row = {"t": t, "theta_deg": float(np.rad2deg(theta)),
                       "before_start_deg": relative_deg(model, theta, theta_start),
                       "gap_mm": 1000 * c.distance, "pair": list(c.pair),
                       "base_off_model_mm": 1000 * off}
                text = (f"  {datetime.now():%H:%M:%S}: {row['before_start_deg']:5.1f} deg before "
                        f"the start: model gap {row['gap_mm']:6.1f} mm ({c.pair[0]} vs "
                        f"{c.pair[1]}); base {row['base_off_model_mm']:.1f} mm off the run's model")
                if sim is not None:
                    err = np.angle(np.exp(1j * (theta - sim.truth_angle(t))))
                    row["theta_error_deg"] = float(np.rad2deg(err))
                    text += f"; angle error {np.rad2deg(err):+.1f} deg (truth)"
                log(text)
                rows.append(row)
            time.sleep(max(0.0, 1.0 - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        log("  (stopped)")
    return rows


def cmd_waitpose(args, log: Log) -> dict:
    """A run's waiting pose against the real puzzle: there with the turntable stopped,
    then the model's gap at the angle the camera sees while the turntable is turned by
    hand; back to q_home."""
    from execution.timing import RobotTiming
    from planning.approach import plan_approach
    from planning.soft_collision import SoftScene
    if not args.run:
        raise SystemExit("--run RUN needed (a run_solver folder or its name under results/runs)")
    folder, summary = load_run(args.run)
    model, q_wait, theta_start, entry, margin = run_waiting(summary)
    log(f"run {folder.name}: waiting pose {np.rad2deg(q_wait).round(1).tolist()} deg, entry "
        f"{1000 * entry:.0f} mm, start angle {np.rad2deg(theta_start):+.1f} deg; the placement "
        f"must be the run's (the base not moved since)")
    exact = SoftScene(model, margin=0.0, hoop_puzzle_margin=0.0, hoop_base_margin=0.0)
    log(f"swept clearance (no margins): {1000 * exact.swept_clearance(q_wait)[0]:.1f} mm")
    wait_gap_table(exact, model, q_wait, theta_start, log)
    with connected(args, log) as (robot, sim):
        calibration = waitpose_setup(args, sim, model, theta_start, summary)
        timing = RobotTiming(robot, WAIT_SPEED)
        route, how = plan_approach(robot, SoftScene(model, hoop_puzzle_margin=margin), model,
                                   theta_start, timing, robot.q_home, q_wait, entry)
        if route is None:
            raise SystemExit(f"no approach to the waiting pose: {how}")
        log(f"\napproach: {how}")
        confirm(args, f"The turntable STOPPED, the base where it was in the run. The robot "
                      f"moves at speed {WAIT_SPEED} to the waiting pose ({len(route) - 1} moves).")
        robot.set_speed_relative(WAIT_SPEED)
        move_along(robot, route[1:], log)
        if sim is not None:  # the simulator: the turntable turns instead of a hand
            from common.contracts import OMEGA
            sim.set_spin(model.direction * OMEGA)
        log("\nturn the turntable by hand (slowly) toward the closest angle; every second the "
            "model's gap there; Ctrl+C when done")
        rows = watch_wait_gap(robot, sim, model, exact, q_wait, theta_start, calibration, args, log)
        if sim is not None:
            sim.set_spin(0.0)
        note = "" if args.sim else input("\nThe real gap at the closest point [mm] and where "
                                         "(e.g. '4 mm, open end vs ring side, from above'): ")
        log(f"note: {note}")
        confirm(args, "Back to q_home along the approach (turn the puzzle away from the hoop "
                      "first if it touches).")
        move_along(robot, route[-2::-1], log)
        return {"run": folder.name, "q_wait_deg": np.rad2deg(q_wait).tolist(),
                "theta_start_deg": float(np.rad2deg(theta_start)), "entry_mm": 1000 * entry,
                "approach": how, "samples": rows, "note": note}


# --- geometry ---
# The static geometry test (user, 2026-12-05): the turntable STOPPED, the base measured
# by the camera, the hoop put where the model says the puzzle is: a waiting pose with
# the ring square to the top bar and coaxial with it (entry GEOMETRY_ENTRIES before the
# open end), then closer, then over the bar. At each stop the check prints what the
# operator should measure (the gap from the bar's open end to the ring, the gaps
# between the bar and the hole's edge on all four sides) and logs it against the
# measured values. Repeated at several turntable angles: if the model holds every time,
# the problem is in perception while spinning; if not, in the geometry model.

GEOMETRY_SPEED = 0.2
GEOMETRY_ENTRIES = (0.030, 0.015, -0.015)  # m before the open end (negative: over the bar)
GEOMETRY_PRE = 0.10  # m: the pose before the first stop, this much farther out along the bar
GEOMETRY_IMAGES = 5  # images of the standing base, averaged


def static_base(robot, detector, calibration, log: Log, with_ids: bool = False):
    """The standing base from GEOMETRY_IMAGES images: xy [m] (median), yaw [rad] (mean);
    with @with_ids also the marker ids seen (sorted, over all images)."""
    from perception.turntable_orbit import MARKER_HEIGHT_ABOVE_TABLE_M, measure_base_pose
    marker_z = calibration.table_z_m + MARKER_HEIGHT_ABOVE_TABLE_M
    found, ids = [], set()
    for _ in range(GEOMETRY_IMAGES):
        image = robot.grab_image()
        pose = None if image is None else detector.detect(image)
        if pose is not None:
            found.append(measure_base_pose(pose, time.monotonic(), calibration, marker_z))
            ids.update(int(i) for i in pose.corners_by_id)
    if len(found) < 3:
        raise SystemExit(f"the base was found in {len(found)} of {GEOMETRY_IMAGES} images: "
                         f"not enough (is it in view, the robot out of the way?)")
    xy = np.median([m.xy for m in found], axis=0)
    yaw = float(np.angle(np.mean([np.exp(1j * m.yaw) for m in found])))
    spread = 1000 * float(np.max(np.linalg.norm([m.xy - xy for m in found], axis=1)))
    log(f"base from {len(found)} images: ({1000 * xy[0]:.1f}, {1000 * xy[1]:.1f}) mm, yaw "
        f"{np.rad2deg(yaw):+.2f} deg (markers {[m.n_markers for m in found]}, ids "
        f"{sorted(ids)}; spread {spread:.1f} mm)")
    return (xy, yaw, sorted(ids)) if with_ids else (xy, yaw)


def static_model(xy: np.ndarray, yaw: float):
    """A standing TurntableModel (theta 0) whose base is at the measured xy and yaw."""
    from common.contracts import TurntableModel
    zero = TurntableModel(axis_xy=np.zeros(2), base_offset=np.zeros(2), base_yaw=0.0,
                          direction=1, omega=0.0)
    B = zero.base_T(0.0)
    return TurntableModel(axis_xy=np.asarray(xy) - B[:2, 3], base_offset=np.zeros(2),
                          base_yaw=yaw - float(np.arctan2(B[1, 0], B[0, 0])), direction=1,
                          omega=0.0)


def ring_vs_bar(model, q: np.ndarray, kin, theta: float = 0.0) -> dict:
    """What to measure with the hoop at q and the puzzle where @model puts it [mm]: the
    gap from the bar's open end face to the ring's face toward the puzzle (along the bar;
    negative once that face is over the bar, as measured at the lab), and the gaps
    between the hole's edge and the bar's faces (above, below, robot side, far side)."""
    from common.hoop_pose import ring_in_flange
    from planning.wire import BAR_HALF, OPEN_END_X, RING_INNER_RADIUS, RING_THICKNESS, TOP_Z
    P = model.puzzle_T(theta)
    R = np.linalg.inv(P) @ kin.fk(q) @ ring_in_flange()  # the ring in the puzzle frame
    c, n = R[:3, 3], R[:3, 2]
    faces = c[0] + np.array([0.0, -RING_THICKNESS]) * n[0]  # x of the two faces
    near = float(faces.min())  # the face toward the puzzle (the stem)
    axial = near - OPEN_END_X
    y_world = P[:3, 1]  # puzzle +y in the robot frame: which side faces the robot?
    plus_far = float(np.dot(y_world[:2], (P @ np.append(c, 1.0))[:2])) > 0
    gap_plus = RING_INNER_RADIUS - BAR_HALF - c[1]
    gap_minus = RING_INNER_RADIUS - BAR_HALF + c[1]
    return {"axial": 1000 * axial,
            "above": 1000 * (c[2] + RING_INNER_RADIUS - TOP_Z - BAR_HALF),
            "below": 1000 * (TOP_Z - BAR_HALF - c[2] + RING_INNER_RADIUS),
            "robot side": 1000 * (gap_minus if plus_far else gap_plus),
            "far side": 1000 * (gap_plus if plus_far else gap_minus),
            "ring tilt deg": float(np.rad2deg(np.arccos(min(1.0, abs(n[0])))))}


GEOMETRY_WHAT = {
    "axial": "bar's open end face -> the ring's face toward the puzzle, along the bar "
             "(NEGATIVE once that face is over the bar)",
    "above": "hole edge -> bar, above the bar",
    "below": "hole edge -> bar, below the bar",
    "robot side": "hole edge -> bar, on the side facing the robot",
    "far side": "hole edge -> bar, on the side away from the robot"}


def geometry_poses(kin, scene, model, log: Log) -> list[np.ndarray] | None:
    """q_home, the pose GEOMETRY_PRE out, then one per GEOMETRY_ENTRIES: the ring square
    to the bar (tilt 0, any roll), the first the freest, each next the IK closest to the
    previous; None if no free route."""
    from common.hoop_pose import candidates, orientation_grid
    from execution.timing import RobotTiming
    from planning.wire import wire_path
    grid = orientation_grid(tilts=np.array([0.0]))

    def at(entry):
        qs, _ = candidates(kin, model.checkpoint_T(wire_path(0, entry), 0, 0.0), grid, face=-1)
        return [q for q in qs if scene.clearance(q, 0.0).free]

    first = at(GEOMETRY_ENTRIES[0])
    if not first:
        P = model.puzzle_T(0.0)
        tip = P @ np.array([0.085, 0.0, 0.155, 1.0])
        out = P[:2, 0] / np.linalg.norm(P[:2, 0])  # the top bar's outward direction
        away = float(np.rad2deg(np.arccos(np.clip(np.dot(out, tip[:2] / np.linalg.norm(tip[:2])),
                                                  -1, 1))))
        log(f"no reachable, free pose with the ring square to the bar here: the open end "
            f"points {away:.0f} deg away from the line to the robot (0 = straight away from "
            f"it); turn the turntable so the open end points more toward the robot or sideways")
        return None
    first.sort(key=lambda q: -scene.clearance(q, 0.0).distance)
    timing = RobotTiming(kin, GEOMETRY_SPEED)
    for q0 in first[:20]:
        route = [kin.q_home]
        pre = at(GEOMETRY_ENTRIES[0] + GEOMETRY_PRE)
        if not pre:
            continue
        route.append(min(pre, key=lambda q: np.abs(q - q0).max()))
        route.append(q0)
        for e in GEOMETRY_ENTRIES[1:]:
            nxt = at(e)
            if not nxt:
                break
            route.append(min(nxt, key=lambda q: np.abs(q - route[-1]).max()))
        if len(route) != 2 + len(GEOMETRY_ENTRIES):
            continue
        checks, _ = check_moves_static(scene, timing, route)
        if not any(c.hits for c in checks):
            log(f"route: q_home, {100 * GEOMETRY_PRE:.0f} cm out, then the ring "
                + ", ".join(f"{1000 * e:+.0f} mm" for e in GEOMETRY_ENTRIES)
                + f" before the open end; least soft clearance "
                  f"{1000 * min(c.clearance for c in checks):.1f} mm")
            return route
    log("no collision-free route to the poses in the soft model")
    return None


def check_moves_static(scene, timing, qs):
    """check_moves with the turntable standing at 0."""
    from planning.moves import check_moves
    return check_moves(scene, lambda t: 0.0, 0.0, timing, np.array(qs), np.zeros(len(qs), int))


def ask_measured(args) -> dict:
    """The operator's measured values [mm] (blank: not measured)."""
    out = {}
    if args.sim:
        return out
    for key, what in GEOMETRY_WHAT.items():
        while True:
            text = input(f"    measured {key} [mm] ({what}; blank = skip): ").strip()
            if not text:
                break
            try:
                out[key] = float(text.replace(",", "."))
                break
            except ValueError:
                print("    a number in mm, please")
    return out


def geometry_round(robot, sim, calibration, args, log: Log, k: int) -> dict:
    """One turntable angle: the base measured, the poses visited, model vs measured."""
    from perception.aruco_block_detector import ArucoBlockDetector
    from planning.soft_collision import SoftScene
    log(f"\n=== round {k}: turntable standing ===")
    xy, yaw = static_base(robot, ArucoBlockDetector(), calibration, log)
    model = static_model(xy, yaw)
    truth = None
    if sim is not None:  # the simulator's true puzzle, for comparison
        truth = sim_truth_model(sim)
        truth_theta = sim.truth_angle(time.monotonic())
    scene = SoftScene(model)
    route = geometry_poses(robot, scene, model, log)
    if route is None:
        return {"base_xy_mm": (1000 * xy).tolist(), "base_yaw_deg": float(np.rad2deg(yaw)),
                "route": None}
    stops = []
    confirm(args, f"The turntable STOPPED. The robot moves at speed {GEOMETRY_SPEED}: "
                  f"{100 * GEOMETRY_PRE:.0f} cm in front of the bar's open end, then the ring "
                  f"square to the bar {1000 * GEOMETRY_ENTRIES[0]:.0f} mm before it.")
    robot.set_speed_relative(GEOMETRY_SPEED)
    move_along(robot, route[1:3], log)
    for i, entry in enumerate(GEOMETRY_ENTRIES):
        if i > 0:
            confirm(args, f"Next: the ring {1000 * entry:+.0f} mm "
                          f"{'before the open end' if entry > 0 else '(OVER the bar)'} "
                          f"(Enter; anything else skips the rest and goes back).") \
                if not args.sim else None
            move_along(robot, [route[2 + i]], log)
        q = robot.get_q()
        pred = ring_vs_bar(model, q, robot)
        log(f"\n  stop {i + 1}: entry {1000 * entry:+.0f} mm; the model says (mm):")
        for key, what in GEOMETRY_WHAT.items():
            line = f"    {key:10s} {pred[key]:7.1f}   ({what})"
            if truth is not None:
                line += f"   truth {ring_vs_bar(truth, q, robot, truth_theta)[key]:7.1f}"
            log(line)
        log(f"    (the ring is tilted {pred['ring tilt deg']:.1f} deg from square to the bar)")
        measured = ask_measured(args)
        for key, value in measured.items():
            log(f"    measured {key}: {value:.1f} mm, model {pred[key]:.1f} mm, "
                f"difference {value - pred[key]:+.1f} mm")
        stops.append({"entry_mm": 1000 * entry, "q_deg": np.rad2deg(q).tolist(),
                      "model_mm": pred, "measured_mm": measured,
                      **({"truth_mm": ring_vs_bar(truth, q, robot, truth_theta)}
                         if truth is not None else {})})
    confirm(args, "Back to q_home the same way.")
    move_along(robot, route[-2::-1], log)
    return {"base_xy_mm": (1000 * xy).tolist(), "base_yaw_deg": float(np.rad2deg(yaw)),
            "stops": stops}


def sim_truth_model(sim):
    """The simulator's true standing task as a TurntableModel."""
    from common.contracts import TurntableModel
    p = sim.placement if hasattr(sim, "placement") else None
    if p is None:
        return None
    return TurntableModel(axis_xy=np.asarray(p.turntable_xy, float),
                          base_offset=np.asarray(p.base_xy, float), base_yaw=float(p.base_yaw),
                          direction=1, omega=0.0)


def cmd_geometry(args, log: Log) -> dict:
    """The static geometry test at several turntable angles (see above)."""
    from perception.homography import Homography
    rounds = []
    with connected(args, log) as (robot, sim):
        if sim is not None:
            from common.cell import WORK_AREA_XY
            from common.placement import TaskScene
            placement = TaskScene().random_placement(np.random.default_rng(args.seed),
                                                     WORK_AREA_XY)
            sim.set_placement(placement)
            sim.placement = placement
            calibration = simulated_calibration()
        else:
            cal = args.calibration or newest_calibration()
            log(f"calibration: {cal}")
            calibration = Homography.load(cal)
        for k in range(1, 10 ** 6):
            if sim is not None:
                if k > args.rounds:
                    break
                sim.set_turntable(np.deg2rad((0.0, 290.0, 97.0, 330.0)[(k - 1) % 4]), 0.0)
            else:
                answer = input(f"\n>>> Round {k}: turn the turntable by hand to a new angle and "
                               f"leave it STOPPED (base and puzzle in view). Enter to measure, "
                               f"q to finish: ").strip().lower()
                if answer == "q":
                    break
            rounds.append(geometry_round(robot, sim, calibration, args, log, k))
    log_geometry_summary(rounds, log)
    return {"rounds": rounds}


def newest_calibration(required: bool = True) -> Path | None:
    """The newest real calibration in data/calibration (None if there is none and not
    @required)."""
    files = sorted((p for p in CALIBRATION_DIR.glob("homography_*.json") if "_sim" not in p.name),
                   key=lambda p: p.stat().st_mtime)
    if not files:
        if not required:
            return None
        raise SystemExit("no calibration: run 'lab_check.py calibrate' or pass --calibration")
    return files[-1]


def log_geometry_summary(rounds: list, log: Log) -> None:
    """Measured minus model per quantity over all rounds and stops."""
    diffs: dict = {}
    for r in rounds:
        for s in r.get("stops", []):
            for key, value in s["measured_mm"].items():
                diffs.setdefault(key, []).append(value - s["model_mm"][key])
    log("\n=== summary: measured - model [mm] ===")
    if not diffs:
        log("  nothing measured")
    for key, d in diffs.items():
        log(f"  {key:10s} n {len(d)}: mean {np.mean(d):+.1f}, min {np.min(d):+.1f}, "
            f"max {np.max(d):+.1f}")
    log("  all within ~2 mm at every angle: the static geometry holds (look at perception "
        "while spinning); a consistent or angle-dependent offset: the geometry model is off")


# --- base: where the camera puts the base centre (puzzle removed) ---
# The ring held flat (axis vertical) over the base centre the camera reports, its lower
# face BASE_HOVER above the base plate's top; the operator measures from the ring's
# outer edge (straight down) to the base plate's four outer edges and the height. The
# base is a 125 mm square (models/meshes/base.stl), its centre the base frame's origin.
BASE_HALF = 0.0625  # m, half the base plate's side
BASE_PLATE_TOP = 0.005  # m, the white plate's top in the base frame (the markers' relief +0.6 mm)
BASE_HOVER = 0.030  # m, the ring's lower face above the plate's top
BASE_PRE = 0.10  # m, the pose before: this much higher
BASE_WHAT = {
    "near": "ring's outer edge -> base edge, on the side TOWARD the robot",
    "far": "ring's outer edge -> base edge, on the side AWAY from the robot",
    "left": "ring's outer edge -> base edge, on the LEFT as in the camera image (seen "
            "from above, the robot at the TOP: the robot's own right)",
    "right": "ring's outer edge -> base edge, on the RIGHT (same view: the robot's left)",
    "height": "base plate's white top -> the ring's lower face (correct for the drop "
              "when the brakes engage)"}


def without_puzzle(scene):
    """@scene without the puzzle (removed from the base for the base check)."""
    tags = np.array(scene.obs.tag)
    ia, ib = scene._env_roots
    keep = tags[ib] != "puzzle"
    scene._env_roots = (ia[keep], ib[keep])
    return scene


def ring_vs_base(model, q: np.ndarray, kin, theta: float = 0.0) -> dict:
    """What to measure with the ring at q over the base where @model puts it [mm]: the
    gaps from the ring's outer edge to the plate's edges toward/away from the robot and
    left/right of it (each the plate edge whose normal is closest to that direction),
    and the ring's lower face above the plate's top."""
    from common.hoop_pose import ring_in_flange
    from planning.wire import RING_OUTER_RADIUS, RING_THICKNESS
    B = model.base_T(theta)
    R = np.linalg.inv(B) @ kin.fk(q) @ ring_in_flange()  # the ring in the base frame
    c, n = R[:3, 3], R[:3, 2]
    lower = min(c[2], c[2] - RING_THICKNESS * n[2]) - BASE_PLATE_TOP
    out_dir = B[:2, 3] / np.linalg.norm(B[:2, 3])  # from the robot to the base, world
    # left in the camera image (seen from above, the robot at the top): the robot's right
    left_dir = np.array([out_dir[1], -out_dir[0]])
    out = {}
    for name, want in (("far", out_dir), ("near", -out_dir), ("left", left_dir),
                       ("right", -left_dir)):
        axes = [(B[:2, 0], 0, 1.0), (-B[:2, 0], 0, -1.0), (B[:2, 1], 1, 1.0),
                (-B[:2, 1], 1, -1.0)]
        _, k, sign = max(axes, key=lambda a: float(np.dot(a[0], want)))
        out[name] = 1000 * (BASE_HALF - sign * c[k] - RING_OUTER_RADIUS)
    out["height"] = 1000 * lower
    out["ring tilt deg"] = float(np.rad2deg(np.arccos(min(1.0, abs(n[2])))))
    return out


def base_offset(meas: dict, pred: dict) -> dict:
    """Where the real base centre is relative to the camera's [mm]: toward the robot's
    far side and left (from the gaps measured on both sides), and higher."""
    out = {}
    for name, a, b in (("far", "near", "far"), ("left", "right", "left")):
        if a in meas and b in meas:  # the ring further toward b than the model: the base is the other way
            out[name] = ((meas[b] - meas[a]) - (pred[b] - pred[a])) / 2
    if "height" in meas:
        out["lower"] = meas["height"] - pred["height"]
    return out


def ask_values(args, what: dict) -> dict:
    """The operator's measured values [mm] for the keys of @what (blank: not measured)."""
    out = {}
    if args.sim:
        return out
    for key, text in what.items():
        while True:
            answer = input(f"    measured {key} [mm] ({text}; blank = skip): ").strip()
            if not answer:
                break
            try:
                out[key] = float(answer.replace(",", "."))
                break
            except ValueError:
                print("    a number in mm, please")
    return out


def base_route(robot, scene, model, log: Log) -> list | None:
    """q_home, the flat ring BASE_PRE above the target, the ring over the base centre:
    checked in the soft model (without the puzzle); None if there is none."""
    from execution.timing import RobotTiming
    from common.hoop_pose import ring_in_flange
    from planning.wire import RING_THICKNESS
    B = model.base_T(0.0)
    centre = B[:3, 3] + B[:3, 2] * (BASE_PLATE_TOP + BASE_HOVER + RING_THICKNESS / 2)
    flange_of_ring = np.linalg.inv(ring_in_flange())
    pre = flat_ring_pose(robot, scene, centre + np.array([0, 0, BASE_PRE]), flange_of_ring,
                         robot.q_home)
    if pre is None:
        log("no free flat-ring pose above the base: move the base closer to the robot")
        return None
    target = flat_ring_pose(robot, scene, centre, flange_of_ring, pre)
    if target is None:
        log("no free flat-ring pose over the base centre")
        return None
    route = [robot.q_home, pre, target]
    checks, _ = check_moves_static(scene, RobotTiming(robot, GEOMETRY_SPEED), route)
    if any(c.hits for c in checks):
        log("the route to the base collides in the soft model")
        return None
    log(f"route: q_home, {100 * BASE_PRE:.0f} cm above, the ring flat over the base centre; "
        f"least soft clearance {1000 * min(c.clearance for c in checks):.1f} mm")
    return route


def base_round(robot, sim, calibration, args, log: Log, k: int) -> dict:
    """One placement: the base measured, the ring over its centre, model vs measured."""
    from perception.aruco_block_detector import ArucoBlockDetector
    from planning.soft_collision import SoftScene
    log(f"\n=== round {k} ===")
    xy, yaw, ids = static_base(robot, ArucoBlockDetector(), calibration, log, with_ids=True)
    model = static_model(xy, yaw)
    row = {"base_xy_mm": (1000 * xy).tolist(), "base_yaw_deg": float(np.rad2deg(yaw)),
           "marker_ids": ids}
    route = base_route(robot, without_puzzle(SoftScene(model)), model, log)
    if route is None:
        return row
    confirm(args, f"The PUZZLE REMOVED, the turntable STOPPED. The robot moves at speed "
                  f"{GEOMETRY_SPEED}: the ring flat {100 * BASE_PRE:.0f} cm above the base, then "
                  f"down to {1000 * BASE_HOVER:.0f} mm above it, over its centre as the camera "
                  f"sees it.")
    robot.set_speed_relative(GEOMETRY_SPEED)
    move_along(robot, route[1:], log)
    q = robot.get_q()
    pred = ring_vs_base(model, q, robot)
    log(f"\n  the model says (mm), ring centred over the base:")
    truth = None
    if sim is not None:
        truth = ring_vs_base(sim_truth_model(sim), q, robot, sim.truth_angle(time.monotonic()))
    for key, what in BASE_WHAT.items():
        log(f"    {key:7s} {pred[key]:7.1f}   ({what})"
            + (f"   truth {truth[key]:7.1f}" if truth is not None else ""))
    log(f"    (the ring is tilted {pred['ring tilt deg']:.1f} deg from flat)")
    measured = ask_values(args, BASE_WHAT) if truth is None else {
        key: truth[key] for key in BASE_WHAT}
    for key, value in measured.items():
        log(f"    measured {key}: {value:.1f} mm, model {pred[key]:.1f} mm, "
            f"difference {value - pred[key]:+.1f} mm")
    off = base_offset(measured, pred)
    if off:
        log("  the real base centre vs the camera's: "
            + ", ".join(f"{v:+.1f} mm {name}" for name, v in off.items())
            + "  (far: away from the robot; left: as in the camera image, the robot at the "
              "top; lower: the "
              "ring is that much higher than the model, i.e. the base lower)")
    confirm(args, "Back to q_home the same way.")
    move_along(robot, route[-2::-1], log)
    row.update(q_deg=np.rad2deg(q).tolist(), model_mm=pred, measured_mm=measured,
               offset_mm=off, **({"truth_mm": truth} if truth is not None else {}))
    return row


def cmd_base(args, log: Log) -> dict:
    """Where the camera puts the base centre, against a ruler (see above)."""
    from perception.homography import Homography
    rounds = []
    with connected(args, log) as (robot, sim):
        if sim is not None:
            from common.cell import WORK_AREA_XY
            from common.placement import TaskScene
            placement = TaskScene().random_placement(np.random.default_rng(args.seed),
                                                     WORK_AREA_XY)
            sim.set_placement(placement)
            sim.placement = placement
            calibration = simulated_calibration()
        else:
            cal = args.calibration or newest_calibration()
            log(f"calibration: {cal}")
            calibration = Homography.load(cal)
        for k in range(1, 10 ** 6):
            if sim is not None:
                if k > args.rounds:
                    break
                sim.set_turntable(np.deg2rad((0.0, 290.0, 97.0, 330.0)[(k - 1) % 4]), 0.0)
            else:
                answer = input(
                    f"\n>>> Round {k}: the PUZZLE REMOVED from the base, the turntable "
                    f"STOPPED. Suggested: round 1 marker 1 covered (only 2 visible), round 2 "
                    f"marker 2 covered (only 1 visible), round 3 both visible, then other "
                    f"turntable angles. Enter to measure, q to finish: ").strip().lower()
                if answer == "q":
                    break
            rounds.append(base_round(robot, sim, calibration, args, log, k))
    log("\n=== summary: the real base centre vs the camera's [mm] ===")
    for r in rounds:
        if r.get("offset_mm"):
            log(f"  markers {r['marker_ids']}, yaw {r['base_yaw_deg']:+.0f} deg: "
                + ", ".join(f"{v:+.1f} {name}" for name, v in r["offset_mm"].items()))
    log("  the same offset whatever is visible: the calibration (homography / marker "
        "height); different per marker: the marker offsets (DEFAULT_OFFSETS_UV)")
    return {"rounds": rounds}


# --- offset: is the base check's horizontal offset fittable, and in which frame? ---
# Base-check rounds (the puzzle removed, both markers visible) with the base turned to
# clearly different angles: the offset of the real base centre from the camera's,
# per round in the world (robot x, y) and in the base's own frame. Three fits:
#   world  the same world vector in every round (calibration, the robot's frame)
#   base   the same vector in the base's frame, turning with it (markers vs plate,
#          the puzzle on the base)
#   both   one of each (needs the angles spread)
# Fittable: the best fit leaves at most OFFSET_FIT_RMS, the angles cover the circle
# well enough to tell world from base (no gap between them over OFFSET_MAX_GAP), and the
# other fit is clearly worse. The heights ("lower") are collected too (the table fit).
OFFSET_FIT_RMS = 2.5  # mm, the fit's residual allowed (ruler ~1 mm + camera ~1 mm)
OFFSET_MAX_GAP = 150.0  # deg, the largest gap between the base angles allowed
OFFSET_MIN_ROUNDS = 4
OFFSET_SIM_ANGLES = (0.0, 90.0, 180.0, 270.0)


def round_offset(row: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """A base round's offset (real base centre - camera's) [mm] as a world vector, and
    the base's rotation (2x2, base frame -> world); None without both pairs of gaps."""
    off = row.get("offset_mm") or {}
    if "far" not in off or "left" not in off:
        return None
    xy = np.asarray(row["base_xy_mm"], float) / 1000
    out = xy / np.linalg.norm(xy)
    left = np.array([out[1], -out[0]])  # left in the camera image (the robot at the top)
    world = off["far"] * out + off["left"] * left
    B = static_model(xy, np.deg2rad(row["base_yaw_deg"])).base_T(0.0)
    return world, B[:2, :2]


def largest_angle_gap(angles_deg: list[float]) -> float:
    """The largest gap [deg] between the angles around the circle (360 for one)."""
    a = np.sort(np.mod(angles_deg, 360.0))
    if len(a) < 2:
        return 360.0
    return float(np.max(np.diff(np.append(a, a[0] + 360.0))))


def fit_offsets(rounds: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """The three fits (world, base, both) of the rounds' offsets [mm]: the fitted
    vectors and the residual RMS of each."""
    W = np.array([w for w, _ in rounds])
    Rs = [R for _, R in rounds]
    out = {}
    c = W.mean(axis=0)
    out["world"] = {"world_mm": c.tolist(),
                    "rms_mm": float(np.sqrt(np.mean(np.sum((W - c) ** 2, axis=1))))}
    b = np.mean([R.T @ w for w, R in rounds], axis=0)
    res = np.array([w - R @ b for w, R in rounds])
    out["base"] = {"base_mm": b.tolist(), "rms_mm": float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))}
    if len(rounds) >= 3:
        A = np.vstack([np.hstack([np.eye(2), R]) for R in Rs])
        p, *_ = np.linalg.lstsq(A, W.ravel(), rcond=None)
        res = A @ p - W.ravel()
        out["both"] = {"world_mm": p[:2].tolist(), "base_mm": p[2:].tolist(),
                       "rms_mm": float(np.sqrt(np.mean(res.reshape(-1, 2) ** 2) * 2))}
    return out


def offset_verdict(fits: dict, gap_deg: float, n: int) -> tuple[str, str]:
    """(verdict, explanation): 'none', 'world', 'base', 'both', 'more data' or 'not
    fittable'."""
    if n < OFFSET_MIN_ROUNDS or gap_deg > OFFSET_MAX_GAP:
        why = []
        if n < OFFSET_MIN_ROUNDS:
            why.append(f"{n} rounds (at least {OFFSET_MIN_ROUNDS})")
        if gap_deg > OFFSET_MAX_GAP:
            why.append(f"the base angles leave a {gap_deg:.0f} deg gap (at most "
                       f"{OFFSET_MAX_GAP:.0f}): turn it to the missing side")
        return "more data", "; ".join(why)
    w, b = fits["world"]["rms_mm"], fits["base"]["rms_mm"]
    both = fits.get("both", {}).get("rms_mm", np.inf)
    best = min(w, b)
    size = float(np.linalg.norm(fits["world"]["world_mm"]))
    if w <= OFFSET_FIT_RMS and size <= OFFSET_FIT_RMS:
        return "none", (f"no offset to fit: the rounds agree within {w:.1f} mm RMS around "
                        f"{size:.1f} mm")
    if best <= OFFSET_FIT_RMS and max(w, b) > 2 * best:
        kind = "world" if w < b else "base"
        return kind, (f"a constant offset in the {kind} frame fits ({best:.1f} mm RMS; the "
                      f"other frame {max(w, b):.1f} mm)")
    if both <= OFFSET_FIT_RMS:
        return "both", (f"a world and a base-frame part together fit ({both:.1f} mm RMS; "
                        f"world alone {w:.1f}, base alone {b:.1f})")
    return "not fittable", (f"no constant offset fits (world {w:.1f}, base {b:.1f}, both "
                            f"{both:.1f} mm RMS; at most {OFFSET_FIT_RMS} allowed): the error "
                            f"changes with the place, not a fixed offset")


def cmd_offset(args, log: Log) -> dict:
    """Base-check rounds at several base angles; decides whether the horizontal offset
    is a fixed one, in which frame, and fits it (see above)."""
    from common.cell import TABLE_Z
    from perception.homography import Homography
    rows = []
    log(f"TABLE_Z {1000 * TABLE_Z:.1f} mm ({'--fitted' if args.fitted else 'not fitted'})")
    with connected(args, log) as (robot, sim):
        if sim is not None:
            from common.cell import WORK_AREA_XY
            from common.placement import TaskScene
            placement = TaskScene().random_placement(np.random.default_rng(args.seed),
                                                     WORK_AREA_XY)
            sim.set_placement(placement)
            sim.placement = placement
            calibration = simulated_calibration()
        else:
            cal = args.calibration or newest_calibration()
            log(f"calibration: {cal}")
            calibration = Homography.load(cal)
        for k in range(1, 10 ** 6):
            yaws = [r["base_yaw_deg"] for r in rows if round_offset(r) is not None]
            if sim is not None:
                if k > max(args.rounds, OFFSET_MIN_ROUNDS):
                    break
                sim.set_turntable(np.deg2rad(OFFSET_SIM_ANGLES[(k - 1) % 4]), 0.0)
            else:
                hint = ("leave the turntable where it is for now" if not yaws else
                        f"turn the TURNTABLE (not the base on it) about 90 deg further; "
                        f"angles so far {[round(y) for y in yaws]}, largest gap "
                        f"{largest_angle_gap(yaws):.0f} deg")
                answer = input(
                    f"\n>>> Round {k}: the PUZZLE REMOVED, BOTH markers visible, the turntable "
                    f"STOPPED; {hint}. Enter to measure, q to finish: ").strip().lower()
                if answer == "q":
                    break
            row = base_round(robot, sim, calibration, args, log, k)
            rows.append(row)
            if len(row.get("marker_ids", [])) < 2:
                log("  only one marker was visible: this round still counts, but both are better "
                    "(the per-marker offsets stay out of it)")
            pair = round_offset(row)
            if pair is not None:
                w, R = pair
                b = R.T @ w
                row["offset_world_mm"], row["offset_base_mm"] = w.tolist(), b.tolist()
                log(f"  offset: world ({w[0]:+.1f}, {w[1]:+.1f}) mm, base frame ({b[0]:+.1f}, "
                    f"{b[1]:+.1f}) mm")
    pairs = [(r, round_offset(r)) for r in rows]
    pairs = [(r, p) for r, p in pairs if p is not None]
    log("\n=== offset: is it fittable? ===")
    result: dict = {"rounds": rows, "table_z_mm": 1000 * TABLE_Z, "fitted": bool(args.fitted)}
    for r, (w, R) in pairs:
        b = R.T @ w
        log(f"  yaw {r['base_yaw_deg']:+6.0f} deg at ({r['base_xy_mm'][0]:.0f}, "
            f"{r['base_xy_mm'][1]:.0f}) mm, markers {r['marker_ids']}: world ({w[0]:+5.1f}, "
            f"{w[1]:+5.1f}), base ({b[0]:+5.1f}, {b[1]:+5.1f}) mm")
    if pairs:
        fits = fit_offsets([p for _, p in pairs])
        gap = largest_angle_gap([r["base_yaw_deg"] for r, _ in pairs])
        verdict, why = offset_verdict(fits, gap, len(pairs))
        log(f"  world fit: ({fits['world']['world_mm'][0]:+.1f}, {fits['world']['world_mm'][1]:+.1f})"
            f" mm, residual {fits['world']['rms_mm']:.1f} mm RMS")
        log(f"  base fit:  ({fits['base']['base_mm'][0]:+.1f}, {fits['base']['base_mm'][1]:+.1f})"
            f" mm in the base frame, residual {fits['base']['rms_mm']:.1f} mm RMS")
        if "both" in fits:
            f = fits["both"]
            log(f"  both:      world ({f['world_mm'][0]:+.1f}, {f['world_mm'][1]:+.1f}) + base "
                f"({f['base_mm'][0]:+.1f}, {f['base_mm'][1]:+.1f}) mm, residual {f['rms_mm']:.1f}"
                f" mm RMS")
        log(f"  angles cover the circle with a largest gap of {gap:.0f} deg")
        log(f"VERDICT: {verdict}: {why}")
        result.update(fits=fits, largest_gap_deg=gap, verdict=verdict, why=why)
    lower = [r["offset_mm"]["lower"] for r in rows if "lower" in (r.get("offset_mm") or {})]
    if lower:
        log(f"heights: the ring {-np.mean(lower):.1f} mm closer to the base than the model "
            f"(spread {np.ptp(lower):.1f} mm, {len(lower)} rounds) with TABLE_Z "
            f"{1000 * TABLE_Z:.1f} mm: the table fit would move by {-np.mean(lower):+.1f} mm")
        result["height_mm"] = {"mean_closer": float(-np.mean(lower)), "spread": float(np.ptp(lower))}
    return result


CHECKS = {"dims": cmd_dims, "calibrate": cmd_calibrate, "timing": cmd_timing,
          "turntable": cmd_turntable, "fov": cmd_fov, "waitpose": cmd_waitpose,
          "geometry": cmd_geometry, "base": cmd_base, "hoop": cmd_hoop,
          "offset": cmd_offset}


def main() -> None:
    """Parses the command line, runs the chosen check and writes its summary.json."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=tuple(CHECKS))
    ap.add_argument("--rounds", type=int, default=2, help="geometry / base --sim: rounds; "
                    "hoop: spots (1-3)")
    ap.add_argument("--seed", type=int, default=0, help="geometry / base --sim: the placement")
    ap.add_argument("--run", help="waitpose: the run_solver folder (or its name under "
                    "results/runs) whose waiting pose to check")
    ap.add_argument("--sim", action="store_true", help="against the standalone simulator")
    ap.add_argument("--fitted", action="store_true", help="the corrections fitted to the lab's "
                    "checks (common/fitted.py: the table 9.4 mm higher)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--calibration", type=Path, help="camera calibration JSON (default: the "
                    "newest real one; calibrate: the one whose image places the points)")
    ap.add_argument("--images", type=int, default=10, help="turntable: images for the fit; "
                    "fov / waitpose --sim: how many")
    ap.add_argument("--track", type=float, default=30.0, help="turntable: tracker seconds")
    ap.add_argument("--ring-fallback", action="store_true",
                    help="calibrate: also use the (less accurate) blue-ring fit where the hole "
                         "detector finds nothing")
    args = ap.parse_args()
    folder = OUT / f"{datetime.now():%Y%m%d_%H%M%S}_{args.check}{'_sim' if args.sim else ''}"
    log = Log(folder)
    where = "no robot" if args.check == "dims" else "simulator" if args.sim else "REAL ROBOT"
    log(f"lab check '{args.check}' ({where}); results in {folder}")
    if args.fitted:
        from common.cell import TABLE_Z
        log(f"--fitted: the lab-fitted corrections on (TABLE_Z {1000 * TABLE_Z:.1f} mm)")
    result = CHECKS[args.check](args, log)
    (folder / "summary.json").write_text(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
