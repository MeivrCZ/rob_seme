"""The simulated robot in its own process: a standalone environment.

Part of the simulator; run_solver.py starts it unless ``--real`` is given.
CRS93Sim (simulation.crs93_sim) runs its scene, renderer, collision monitor and
viewer as threads. In the same process as the solver they compete with it for
Python's interpreter lock and slow planning down many times over. Here the
simulator runs in a separate process and the solver only gets what the real
station offers:

* `SimProcess.robot`: a `ctu_crs.CRS93` with the real interface. Kinematics
  (fk, ik, limits, q_home) are computed locally; the robot and camera commands
  (initialize, move_to_q, get_q, in_motion, wait_for_motion_stop, grab_image,
  speed and acceleration settings, homing, release) go to the simulator
  process. A hard collision there raises simulation.crs93_sim.CollisionError here.
* The scene setup (placement, turntable angle and spin) and the ground truth
  for evaluation (true turntable angle, recorded true arm motion) are NOT on
  the robot: they belong to the test script, through the SimProcess itself.

Example:
    ::

        with SimProcess(port=8080) as sim:
            sim.set_placement(Placement(...))
            sim.set_turntable(angle=0.0, omega=0.0)
            robot = sim.robot          # use like ctu_crs.CRS93
            robot.initialize(home=False)
            robot.move_to_q(q)
            image = robot.grab_image()

Usage:
    A smoke test (a small move and an image), from the project root (final/)::

        uv run simulation/sim_process.py     # viewer on http://localhost:8080
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ctu_crs import CRS93

if __package__ in (None, ""):  # run as a file: final/ on the import path (its packages)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Robot and camera commands forwarded to the simulator (everything else of the
# CRS93 interface, e.g. fk, ik, in_limits, set_speed_relative, runs locally).
COMMANDS = ("initialize", "move_to_q", "get_q", "in_motion", "wait_for_motion_stop",
            "grab_image", "set_speed", "set_acceleration", "soft_home", "hard_home",
            "release", "reset_motors")
ATTRIBUTES = ("camera_delay",)  # read once from the simulator
RECORD_DT = 0.02  # s, period of the recorded true arm configuration
RECORD_SPAN = 600.0  # s, how long the record reaches back


@dataclass
class _Truth:
    """Ground truth the simulator process keeps for the test script.

    Attributes:
        track: (time.monotonic(), true q) every RECORD_DT, RECORD_SPAN back.
        grab_sent: When each grab_image reply was sent (time.monotonic()).
        running: The recording thread runs while True.
    """

    track: list[tuple[float, np.ndarray]] = field(default_factory=list)
    grab_sent: list[float] = field(default_factory=list)
    running: bool = True


@dataclass
class _RemoteError:
    """An exception raised in the simulator process, as received by the caller.

    Sent over the pipe as a plain tuple of the fields (picklable whatever
    module this one runs as).

    Attributes:
        type_name: Name of the exception type.
        message: str() of the exception.
        collision: (time, hits, q_stop, q_start) of a CollisionError, else None.
        trace: The formatted traceback.
    """

    type_name: str
    message: str
    collision: tuple | None
    trace: str


def _sim_time(robot, t: float) -> float:
    """Convert time.monotonic() ``t`` [s] to the simulator's clock [s]."""
    return (t - robot._t_start) * robot._time_scale


def _record(robot, truth: _Truth) -> None:
    """Record the true arm configuration every RECORD_DT until truth.running is False."""
    while truth.running:
        t = time.monotonic()
        truth.track.append((t, robot._q_at(_sim_time(robot, t))))
        while truth.track and truth.track[0][0] < t - RECORD_SPAN:
            truth.track.pop(0)
        time.sleep(RECORD_DT)


def _set_turntable(viewer, angle: float, omega: float) -> None:
    """Set the turntable at ``angle`` [rad] now, spinning at ``omega`` [rad/s] from now on."""
    with viewer._spin_lock:
        viewer._t_ref, viewer._angle_ref, viewer._omega = viewer.clock(), angle, omega
    viewer._notify_change()


def _truth_grabs(robot, grab_sent: list[float], since: float) -> list[tuple]:
    """Return the grab_image timings since ``since`` [s] in time.monotonic(), with the reply's send time."""
    mono = [tuple(robot._t_start + x / robot._time_scale for x in g)
            for g in list(robot.grab_log)]
    return [g + (sent,) for g, sent in zip(mono, grab_sent[-len(mono):])
            if g[0] >= since] if mono else []


def _scene_request(robot, truth: _Truth, name: str, args: tuple):
    """Answer a scene setup or ground truth request (see SimProcess).

    Raises:
        ValueError: For an unknown request.
    """
    viewer = robot.viewer
    if name == "set_placement":
        return viewer.set_placement(*args)
    if name == "set_turntable":  # static angle and spin from now on
        _set_turntable(viewer, *args)
        return None
    if name == "set_spin":  # spin from now on, from the current angle
        return viewer.set_spin(*args)
    if name == "truth_angle":
        return float(viewer.turntable_angle(_sim_time(robot, args[0])))
    if name == "truth_track":
        return [(t, q) for t, q in list(truth.track) if t >= args[0]]
    if name == "truth_grabs":  # grab_image timings, time.monotonic()
        return _truth_grabs(robot, truth.grab_sent, args[0])
    raise ValueError(f"unknown scene request {name}")


def _remote_error(error: Exception) -> tuple:
    """Pack ``error`` for the caller: the fields of _RemoteError, as a tuple."""
    record = None
    if type(error).__name__ == "CollisionError":
        record = (error.time, error.hits, error.q_stop, error.q_start)
    return (type(error).__name__, str(error), record, traceback.format_exc())


def _serve(conn, port: int, sim_kwargs: dict) -> None:
    """Run the simulator process: CRS93Sim, answering requests until "stop".

    Args:
        conn: This process's end of the pipe.
        port: The viewer's port.
        sim_kwargs: Keyword arguments for CRS93Sim.
    """
    from simulation.crs93_sim import CRS93Sim
    robot = CRS93Sim(port=port, keep_alive=False, **sim_kwargs)
    truth = _Truth()
    threading.Thread(target=_record, args=(robot, truth), daemon=True).start()
    conn.send(("ready", {name: getattr(robot, name) for name in ATTRIBUTES}))
    while True:
        kind, name, args, kwargs = conn.recv()
        try:
            if kind == "stop":
                conn.send(("ok", None))
                break
            if kind == "robot":
                value = getattr(robot, name)(*args, **kwargs)
                if name == "grab_image":  # the reply's send time, for truth_grabs
                    conn.send(("ok", value))
                    truth.grab_sent.append(time.monotonic())
                    continue
            else:
                value = _scene_request(robot, truth, name, args)
            conn.send(("ok", value))
        except Exception as error:  # report it to the caller; the simulator keeps running
            conn.send(("error", _remote_error(error)))
    truth.running = False
    robot.stop()


class _Link:
    """Request/response over a pipe (one caller at a time)."""

    def __init__(self, conn) -> None:
        """Wrap the pipe end ``conn``."""
        self._conn = conn
        self._lock = threading.Lock()

    def call(self, kind: str, name: str, *args, **kwargs):
        """Send a request and return its result; re-raise the simulator's errors.

        Args:
            kind: "robot", "scene" or "stop".
            name: The command or request name.
            *args: Its positional arguments.
            **kwargs: Its keyword arguments.

        Raises:
            CollisionError: The simulated robot collided.
            RuntimeError: Any other error in the simulator.
        """
        with self._lock:
            self._conn.send((kind, name, args, kwargs))
            status, value = self._conn.recv()
        if status == "ok":
            return value
        error = _RemoteError(*value)
        if error.type_name == "CollisionError":
            from simulation.crs93_sim import CollisionError, _Collision
            t, hits, q_stop, q_start = error.collision
            raise CollisionError(error.message,
                                 _Collision(t, t, hits, q_stop, q_start))
        raise RuntimeError(f"simulator: {error.type_name}: {error.message}\n{error.trace}")


class RemoteCRS93(CRS93):
    """ctu_crs.CRS93 whose robot and camera commands go to the simulator process."""

    def __init__(self, link: _Link, attributes: dict) -> None:
        """Create a local CRS93 (tty_dev=None) forwarding COMMANDS over the link.

        Args:
            link: The link to the simulator process.
            attributes: The simulator's values of ATTRIBUTES.
        """
        super().__init__(tty_dev=None)  # local kinematics, limits and settings
        self._link = link
        for name, value in attributes.items():
            setattr(self, name, value)

    def __getattribute__(self, name: str):
        """Return a forwarding function for COMMANDS, else the local attribute."""
        if name in COMMANDS:
            link = object.__getattribute__(self, "_link")
            return lambda *args, **kwargs: link.call("robot", name, *args, **kwargs)
        return object.__getattribute__(self, name)


class SimProcess:
    """Starts CRS93Sim in its own process; `robot` is the station interface to it.

    Attributes:
        port: The viewer's port.
        robot: The RemoteCRS93, used like ctu_crs.CRS93.
    """

    def __init__(self, port: int = 8080, **sim_kwargs) -> None:
        """Start the simulator and wait until it is ready.

        Args:
            port: The viewer's port.
            **sim_kwargs: Keyword arguments for CRS93Sim (e.g. time_scale).
        """
        context = multiprocessing.get_context("spawn")
        here, there = context.Pipe()
        self._process = context.Process(target=_serve, args=(there, port, sim_kwargs),
                                        daemon=True)
        self._process.start()
        status, attributes = here.recv()
        assert status == "ready", status
        self._link = _Link(here)
        self.port = port
        self.robot = RemoteCRS93(self._link, attributes)

    # --- scene setup (for test scripts, not part of the robot interface) ---

    def set_placement(self, placement) -> None:
        """Place the turntable and the base (a common.placement.Placement)."""
        self._link.call("scene", "set_placement", placement)

    def set_turntable(self, angle: float, omega: float = 0.0) -> None:
        """Set the turntable at ``angle`` [rad] now, turning at ``omega`` [rad/s] (0: standing still)."""
        self._link.call("scene", "set_turntable", float(angle), float(omega))

    def set_spin(self, omega: float) -> None:
        """Turn the turntable at ``omega`` [rad/s] from now on, from its current angle."""
        self._link.call("scene", "set_spin", float(omega))

    # --- ground truth (for evaluating a run, not for the solver) ---

    def truth_angle(self, t: float) -> float:
        """Return the true turntable angle [rad] at time ``t`` [s, time.monotonic()]."""
        return self._link.call("scene", "truth_angle", float(t))

    def truth_grabs(self, since: float = 0.0) -> list[tuple[float, ...]]:
        """Return the grab_image timings since ``since`` [s, time.monotonic()].

        Returns:
            Per call: (image time, collision check done, rendered, planned return, real
            return, reply sent) [s, time.monotonic()].
        """
        return self._link.call("scene", "truth_grabs", float(since))

    def truth_track(self, since: float = 0.0) -> list[tuple[float, np.ndarray]]:
        """Return the true arm configurations recorded since ``since`` [s, time.monotonic()].

        Returns:
            (time [s], q [rad]) pairs, every RECORD_DT.
        """
        return self._link.call("scene", "truth_track", float(since))

    # --- lifetime ---

    def stop(self) -> None:
        """Stop the simulator and its viewer."""
        if self._process.is_alive():
            try:
                self._link.call("stop", "")
            except (EOFError, BrokenPipeError):
                pass
            self._process.join(timeout=10)

    def __enter__(self) -> "SimProcess":
        """Return the running simulator."""
        return self

    def __exit__(self, *exc) -> None:
        """Stop the simulator."""
        self.stop()


def _demo() -> None:
    """Run the smoke test: move a little, grab an image (see the module's Usage)."""
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    with SimProcess() as sim:
        robot = sim.robot
        robot.initialize(home=False)
        q = robot.get_q()
        robot.move_to_q(q + np.deg2rad([10, 0, 0, 0, 0, 0]))
        robot.wait_for_motion_stop()
        print("q", np.round(np.rad2deg(robot.get_q()), 1), "image", robot.grab_image().shape)


if __name__ == "__main__":
    _demo()
