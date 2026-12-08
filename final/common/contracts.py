"""Shared contracts of the solver: the data passed between its parts, and fakes.

Every part of the pipeline exchanges only these types: phase 1 (perception) hands a
PerceptionResult to phase 2 (planning), which hands a PlanningResult to phase 3
(execution). Changing a field breaks the other parts' code. The task numbers in the
docstrings (P1.2, P2.6, ...) are those of the team's solver plan (the team's notes,
Prokop/docs/SOLVER_PLAN.md in the repository); C13 is the contract decision on the
leading side of the hoop.

Conventions (as everywhere in final/):

* Units SI (m, rad, s). Frame: the ctu_crs robot base frame (x forward, y left,
  z up, table at z = cell.TABLE_Z).
* Time: time.monotonic() seconds on the robot computer. A camera measurement
  carries the time the image was TAKEN: grab_image return time - camera delay.
* Turntable angle theta: rotation of the turntable top about its vertical axis,
  counter-clockwise seen from above positive (in the simulation the same as
  SceneViewer.turntable_angle). theta(t) = theta_ref + direction * omega * (t - t_ref).
* Puzzle frame: the puzzle URDF origin (= the D.step origin), seated in the
  base's groove. The hoop path of puzzle D lies in its x-z plane.
* Checkpoint frame: origin on the ring centre's path, z along the direction of
  travel, x along the puzzle frame's +y (perpendicular to the path plane),
  y = z cross x. The hoop roll is measured about z from this x.
* Ring target (decided 2026-11-22, C13): side B of the hoop leads, i.e. the
  ring-centre frame (`hoop_center` of models/hoop.urdf) at a checkpoint with
  roll r is checkpoint_T @ Rx(pi) @ Rz(r): the hoop's -z along the direction of
  travel, side B = the flat side of the ring that faces AWAY from the robot in
  q_home. Only this side is used: with side A leading the arm ends far too
  close to the table at the bottom of the path. The planner's targets are built by
  common.hoop_pose (face -1); the older common.hoop_targets still has side A.
* The puzzle path itself (PuzzlePath of puzzle D) comes from
  planning.puzzle_path.puzzle_path_contract (P2.1).

The fakes (example_model, fake_measurements, example_plan) let
every part be developed and tested before the parts it depends on exist.

Example:
    ::

        # from the repo root: uv run python (final/ on the import path)
        from common.contracts import BaseMeasurement, TurntableModel, Plan
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

SPIN_PERIOD = 28.0  # s per revolution at the slowest speed (measured; the team's notes)
OMEGA = 2 * np.pi / SPIN_PERIOD  # rad/s, magnitude of the turntable speed
CAMERA_DELAY = 0.11  # s, age of the image when grab_image returns (measured, experiment E8)


def rot_z(angle: float) -> np.ndarray:
    """Return the rotation about z as a 4x4 transform.

    Args:
        angle: Angle [rad].

    Returns:
        The homogeneous transform.
    """
    c, s = np.cos(angle), np.sin(angle)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def translation(x: float, y: float, z: float) -> np.ndarray:
    """Return the translation as a 4x4 transform.

    Args:
        x: Offset x [m].
        y: Offset y [m].
        z: Offset z [m].

    Returns:
        The homogeneous transform.
    """
    T = np.eye(4)
    T[:3, 3] = x, y, z
    return T


@functools.lru_cache(maxsize=1)
def _fixed_frames() -> dict[str, np.ndarray]:
    """Load the fixed transforms of the task models (from their URDFs) and constants.

    Cached: the URDFs are read once.

    Returns:
        table_z [m]; T_top: turntable top in the turntable frame; base_z: base
        frame above the top (the foam); T_mount: puzzle in the base frame;
        marker_z: marker surface above the base frame.
    """
    from common.cell import TABLE_Z
    from common.placement import BASE_FOAM, MODELS, load_urdf
    turntable = load_urdf(MODELS / "turntable.urdf")
    base = load_urdf(MODELS / "base.urdf")
    return {
        "table_z": np.array(TABLE_Z),
        "T_top": turntable.get_transform("top", turntable.base_link),
        "base_z": np.array(BASE_FOAM),
        "T_mount": base.get_transform("puzzle_mount", base.base_link),
        "marker_z": np.array(0.0056),  # top of the 0.6 mm marker relief
    }


# --- Phase 1: measurements and the turntable model ---

@dataclass
class BaseMeasurement:
    """One camera measurement of the ArUco base (P1.2 -> P1.3, P3.1).

    Attributes:
        t_capture: Time the image was taken [s, time.monotonic()].
        xy: Base frame origin (the centre of the base), robot frame [m], shape (2,).
        yaw: Rotation of the base frame's x axis about z, robot frame [rad].
        n_markers: Markers detected, 1 or 2 (1: weaker, especially in yaw).
        quality: Optional measure of the fit (e.g. reprojection error [px]);
            None if not available.
    """

    t_capture: float
    xy: np.ndarray
    yaw: float
    n_markers: int
    quality: float | None = None


@dataclass
class TurntableModel:
    """The turntable with the base and the puzzle as a one-joint robot (P1.3 -> P2, P3).

    Chain: robot frame -> turntable axis (axis_xy, on the table) -> revolute
    joint theta about z -> turntable top -> base (base_offset, base_yaw, on
    its foam) -> puzzle (the base's puzzle_mount).

    Attributes:
        axis_xy: Turntable axis on the table, robot frame [m], shape (2,).
        base_offset: Base centre in the turntable top frame [m], shape (2,).
        base_yaw: Base rotation in the turntable top frame [rad].
        direction: +1 counter-clockwise from above, -1 clockwise.
        omega: Speed magnitude [rad/s] (OMEGA unless re-estimated).
        theta_ref: Turntable angle at t_ref [rad].
        t_ref: Reference time [s, time.monotonic()].
        covariance: Optional covariance of the estimated parameters, in the
            order (axis x, axis y, offset x, offset y, base_yaw, theta_ref).
    """

    axis_xy: np.ndarray
    base_offset: np.ndarray
    base_yaw: float
    direction: int
    omega: float = OMEGA
    theta_ref: float = 0.0
    t_ref: float = 0.0
    covariance: np.ndarray | None = None

    def theta_at(self, t: float) -> float:
        """Return the turntable angle at a time.

        Args:
            t: Time [s, time.monotonic()].

        Returns:
            theta [rad] (not wrapped).
        """
        return self.theta_ref + self.direction * self.omega * (t - self.t_ref)

    def top_T(self, theta: float) -> np.ndarray:
        """Return the pose of the turntable top (its centre, top surface) at angle theta.

        Args:
            theta: Turntable angle [rad].

        Returns:
            4x4 transform, robot frame.
        """
        f = _fixed_frames()
        return (translation(*self.axis_xy, float(f["table_z"])) @ rot_z(theta)
                @ f["T_top"])

    def base_T(self, theta: float) -> np.ndarray:
        """Return the pose of the base frame (centre, bottom of the plate) at angle theta.

        Args:
            theta: Turntable angle [rad].

        Returns:
            4x4 transform, robot frame.
        """
        f = _fixed_frames()
        return (self.top_T(theta) @ translation(*self.base_offset, float(f["base_z"]))
                @ rot_z(self.base_yaw))

    def puzzle_T(self, theta: float) -> np.ndarray:
        """Return the pose of the puzzle frame at angle theta.

        Reference implementation; the turntable chain (common.turntable_chain, task
        P1.1) must give the same result.

        Args:
            theta: Turntable angle [rad].

        Returns:
            4x4 transform, robot frame.
        """
        return self.base_T(theta) @ _fixed_frames()["T_mount"]

    def checkpoint_T(self, path: PuzzlePath, i: int, theta: float) -> np.ndarray:
        """Return the pose of checkpoint i of a path at angle theta.

        Args:
            path: The puzzle path.
            i: Checkpoint index.
            theta: Turntable angle [rad].

        Returns:
            4x4 transform, robot frame.
        """
        return self.puzzle_T(theta) @ path.frames[i]

    def measurement_at(self, t: float) -> tuple[np.ndarray, float]:
        """Return what a perfect camera would measure at a time.

        Args:
            t: Capture time [s].

        Returns:
            Base centre xy [m] and base yaw [rad], robot frame.
        """
        T = self.base_T(self.theta_at(t))
        return T[:2, 3].copy(), float(np.arctan2(T[1, 0], T[0, 0]))


# --- Phase 2: path, timing, plan ---

@dataclass
class PuzzlePath:
    """The ring centre's path through the puzzle, in the puzzle frame (P2.1 -> P2).

    Attributes:
        frames: Checkpoint frames in the puzzle frame, shape (N, 4, 4)
            (convention in the module doc), in the order of travel.
        clearance: Radial clearance between the ring and the puzzle at each
            checkpoint with the ring perpendicular to the path [m], shape (N,).
        roll_limits: Allowed roll range per checkpoint [rad], shape (N, 2);
            None if the roll is free everywhere.
        final_index: Index of the checkpoint where the task counts as done
            (hoop low enough above the base).
    """

    frames: np.ndarray
    clearance: np.ndarray
    roll_limits: np.ndarray | None = None
    final_index: int = -1

    @property
    def positions(self) -> np.ndarray:
        """Ring centre positions in the puzzle frame [m], shape (N, 3)."""
        return self.frames[:, :3, 3]

    @property
    def tangents(self) -> np.ndarray:
        """Directions of travel in the puzzle frame, shape (N, 3)."""
        return self.frames[:, :3, 2]


class RobotTiming(Protocol):
    """Timing of the robot's moves (P3.2 -> P2.6, P3.3); implemented by execution.timing."""

    def move_duration(self, q0: np.ndarray, q1: np.ndarray, speed: float) -> float:
        """Return the duration [s] of one coordinated move q0 -> q1.

        Args:
            q0: Start configuration [rad], shape (6,).
            q1: End configuration [rad], shape (6,).
            speed: Relative robot speed [-].
        """

    def blends(self, dq_prev: np.ndarray, dq_next: np.ndarray) -> bool:
        """Return whether the next queued move blends into the previous one (no stop).

        Args:
            dq_prev: Joint displacement of the previous move [rad].
            dq_next: Joint displacement of the next move [rad].
        """


@dataclass
class PhaseEstimate:
    """The tracker's estimate of the turntable's rotation (P3.1 -> P3.3).

    Attributes:
        t: Time of the estimate [s].
        theta: Turntable angle at t [rad].
        omega: Signed angular speed [rad/s] (sign = direction).
        covariance: 2x2 covariance of (theta, omega).
    """

    t: float
    theta: float
    omega: float
    covariance: np.ndarray

    def predict(self, t: float) -> tuple[float, float]:
        """Return the predicted angle and its standard deviation at a time.

        Args:
            t: Time [s].

        Returns:
            theta [rad] and its standard deviation [rad].
        """
        dt = t - self.t
        F = np.array([1.0, dt])
        return self.theta + self.omega * dt, float(np.sqrt(F @ self.covariance @ F))


class PhaseTracker(Protocol):
    """Source of the turntable's rotation during execution (P3.1 -> P3.3).

    The tracker owns its measurements (it grabs and processes camera images
    itself, e.g. in a thread); the executor only asks for the latest estimate.
    """

    def estimate(self) -> PhaseEstimate:
        """Return the latest estimate of the rotation (including all measurements so far)."""


class ModelTracker:
    """A perfect tracker: the rotation of a known TurntableModel (fake for P3.1).

    Attributes:
        model: The model whose theta(t) is reported.
        clock: Time source [s].
    """

    def __init__(self, model: TurntableModel, clock=None) -> None:
        """Create the tracker.

        Args:
            model: The model (in tests: the simulator's truth).
            clock: Time source; time.monotonic by default.
        """
        import time
        self.model = model
        self.clock = clock or time.monotonic

    def estimate(self) -> PhaseEstimate:
        """Return the model's angle now, with zero uncertainty."""
        t = self.clock()
        return PhaseEstimate(t=t, theta=self.model.theta_at(t),
                             omega=self.model.direction * self.model.omega,
                             covariance=np.zeros((2, 2)))


@dataclass
class PlanStep:
    """One checkpoint of a plan.

    Attributes:
        index: Checkpoint index in the PuzzlePath.
        q: Planned configuration [rad], shape (6,).
        roll: Hoop roll at the checkpoint [rad] (convention in the module doc).
        t_rel: Planned arrival time [s] after the start of the traversal: the
            moment the first traversal command (move_to_q of the first step) is
            sent, when the turntable is at Plan.theta_start. The steps are timed
            as queued back to back (execution.timing.RobotTiming.schedule from
            Plan.q_start), so the planned angle at arrival is
            theta_start + direction * OMEGA * t_rel.
        margin: Worst safety margin on the way to this checkpoint
            (dimensionless, > 0 safe; definition in P2.4).
    """

    index: int
    q: np.ndarray
    roll: float
    t_rel: float
    margin: float


@dataclass
class Plan:
    """The planner's result (P2.6, P2.7 -> P3.3).

    Attributes:
        feasible: Whether a plan was found; False means "report unreachable".
        reason: Why not (empty if feasible).
        speed: Relative robot speed the plan is timed for.
        direction: Spin direction it was planned for (+1 / -1).
        theta_start: Turntable angle at which the traversal starts [rad].
        q_start: Configuration at the start of the traversal (pre-entry) [rad].
        steps: The checkpoints in order.
        approach: Configurations from q_home to q_start (collision-free path).
        min_margin: Worst margin of the whole plan.
        speed_sd: Sd of the fitted turntable speed the margins assume [rad/s]
            (planning.uncertainty.Margins.sd_omega); the frozen tracker's speed
            uncertainty in phase 3. None without a perception (zero is then used).
    """

    feasible: bool
    reason: str = ""
    speed: float = 0.0
    direction: int = 1
    theta_start: float = 0.0
    q_start: np.ndarray = field(default_factory=lambda: np.zeros(6))
    steps: list[PlanStep] = field(default_factory=list)
    approach: list[np.ndarray] = field(default_factory=list)
    min_margin: float = 0.0
    speed_sd: float | None = None


# --- Fakes ---

def example_model(direction: int = 1, t_ref: float = 0.0) -> TurntableModel:
    """Return a typical turntable model: in the work area, base slightly off the axis.

    Args:
        direction: Spin direction (+1 / -1).
        t_ref: Reference time [s].

    Returns:
        The model.
    """
    return TurntableModel(axis_xy=np.array([0.45, 0.0]),
                          base_offset=np.array([0.02, -0.01]), base_yaw=0.3,
                          direction=direction, theta_ref=0.0, t_ref=t_ref)


def fake_measurements(model: TurntableModel, times: np.ndarray,
                      sigma_xy: float = 0.002, sigma_yaw: float = np.deg2rad(1.0),
                      p_one_marker: float = 0.1, p_missing: float = 0.0,
                      rng: np.random.Generator | None = None
                      ) -> list[BaseMeasurement]:
    """Generate synthetic camera measurements of a model.

    Args:
        model: The true model.
        times: Capture times [s].
        sigma_xy: Noise of xy [m] (two markers; doubled with one).
        sigma_yaw: Noise of yaw [rad] (two markers; tripled with one).
        p_one_marker: Probability that only one marker is seen.
        p_missing: Probability that no marker is seen (no measurement).
        rng: Random generator (default seed 0).

    Returns:
        The measurements, in time order (missing ones left out).
    """
    rng = rng or np.random.default_rng(0)
    out = []
    for t in times:
        if rng.uniform() < p_missing:
            continue
        one = rng.uniform() < p_one_marker
        xy, yaw = model.measurement_at(t)
        out.append(BaseMeasurement(
            t_capture=float(t),
            xy=xy + rng.normal(0.0, sigma_xy * (2 if one else 1), 2),
            yaw=float(yaw + rng.normal(0.0, sigma_yaw * (3 if one else 1))),
            n_markers=1 if one else 2))
    return out


def example_plan(speed: float = 0.2) -> Plan:
    """Return a hand-made feasible plan (small joint moves near q_home), for the executor.

    Not related to any real path; the structure and the timing are meaningful:
    t_rel from execution.timing.RobotTiming.schedule as the contract requires.

    Args:
        speed: Relative robot speed the plan is timed for.

    Returns:
        The plan.
    """
    from ctu_crs import CRS93

    from execution.timing import RobotTiming
    q_home = np.deg2rad([0.0, 0.0, -45.0, 0.0, -45.0, 0.0])
    qs = [q_home + np.deg2rad([2.0 * i, -1.0 * i, 1.5 * (-1) ** i, 0, 0, 0])
          for i in range(1, 6)]
    arrivals, _ = RobotTiming(CRS93(tty_dev=None), speed).schedule(q_home, qs)
    steps = [PlanStep(index=i, q=q, roll=0.0, t_rel=t, margin=1.0)
             for i, (q, t) in enumerate(zip(qs, arrivals), start=1)]
    return Plan(feasible=True, speed=speed, direction=1, theta_start=0.0,
                q_start=q_home.copy(), steps=steps, approach=[q_home.copy()],
                min_margin=1.0)


# --- Hand-over between the phases of an attempt (run_solver.py) ---

@dataclass
class PerceptionResult:
    """Phase 1 -> phase 2: the fitted turntable and the fit's uncertainties (the margins).

    Attributes:
        model: The fitted turntable model.
        xy_rmse_m: Position residual of the orbit fit [m].
        yaw_rmse_rad: Orientation residual of the orbit fit [rad].
        times: Capture times of the fitted measurements [s].
    """

    model: TurntableModel
    xy_rmse_m: float
    yaw_rmse_rad: float
    times: list[float]


@dataclass
class Prediction:
    """Phase 2's timing of the chosen plan, all [s] after the program start.

    Attributes:
        end_s: When the traversal is predicted to end.
        made_at_s: When the prediction was made.
        approach_model_s: The approach's duration in the timing model.
        start_s: When the traversal is predicted to start (the start angle).
        plan_number: The plan's number in phase 2's output ("plan N"), or None.
    """

    end_s: float
    made_at_s: float
    approach_model_s: float
    start_s: float
    plan_number: int | None = None


@dataclass
class PlanningResult:
    """Phase 2 -> phase 3: the plan to execute, the path that judges it, its timing.

    Attributes:
        plan: The plan (its approach and its traversal steps).
        path: A fine path along the wire (the simulator's judge of the ring's motion).
        prediction: When it is predicted to start and end.
    """

    plan: Plan
    path: PuzzlePath
    prediction: Prediction
