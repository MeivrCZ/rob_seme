"""Phase 3: the executor with the camera tracker (frozen for the traversal), and its timing.

Called by run_solver.py with phase 1's turntable model and phase 2's plan. The camera
tracker (perception.camera_phase_tracker.CameraPhaseTracker) is started right after
perception (start_camera_tracker) so that it is ready by the execution; the executor
freezes it shortly before the traversal and goes on with the fitted model re-anchored
on its last angle (FreezingTracker / FreezingExecutor). Afterwards the timeline is
checked against phase 2's prediction and, on the simulator, the traversal is judged
against the truth (simulation.diagnostics).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common import paths
from common.attempt import (EXEC_OVERHEAD, RUN_LIMIT, STALE_EXTRA_TURNS, STALE_LIMIT,
                            TIME_MARGIN, TRACKER_LOST_AFTER)
from common.contracts import (ModelTracker, PhaseEstimate, Plan, Prediction, PuzzlePath,
                              TurntableModel)
from common.runlog import Log, PhaseFailed
from execution.executor import LEAD, ExecutionResult, Executor
from execution.robot_guard import RobotStopped, check_stopped
from execution.timing import RobotTiming
from perception.aruco_block_detector import ArucoBlockDetector
from perception.homography import Homography

CAMERA_READY_TIMEOUT = 15.0  # s, the camera tracker must confirm the rotation within this


def watch_tracker(camera, stop, log=print) -> None:
    """Log once when the camera tracker loses the markers and once when it finds them again.

    Lost means its latest measurement is older than TRACKER_LOST_AFTER (it then predicts
    from the model). Runs in a thread, polling every 0.1 s; the watch is kept outside
    CameraPhaseTracker so that the tracker itself stays unchanged.

    Args:
        camera: The CameraPhaseTracker.
        stop: A threading.Event that ends the watch.
        log: Function for the messages.
    """
    lost = False
    while not stop.wait(0.1):
        try:
            age = time.monotonic() - camera.estimate().t
        except RuntimeError:
            return
        if not lost and age > TRACKER_LOST_AFTER:
            log("camera tracker: lost aruco, believing model")
            lost = True
        elif lost and age <= TRACKER_LOST_AFTER:
            log("camera tracker: found aruco again, updating model")
            lost = False


class FreezingTracker:
    """The camera tracker until the traversal starts, then the fitted model re-anchored.

    After the freeze the fitted model is re-anchored on the tracker's last angle: over a
    few seconds of traversal the model alone is accurate enough. Its uncertainty is
    kept: the camera's angle sd at the freeze, growing with the fitted speed's sd (the
    one the planner's margins assume), so the executor's MAX_PHASE_SD abort still
    applies during the traversal (it fires on a stale or uncertain anchor or a poor
    speed fit). The camera tracker's own speed sd is not used: it is a placeholder
    (0.8 deg/s) that would pass 3 deg a few seconds into every traversal.

    freeze() stops the camera: nothing needs images during the traversal, so the
    robot's commands do not compete with camera grabs (on the simulator they share one
    link; on the real robot a grab could hold up the interpreter), and late images
    cannot pull the angle off (section 9.6 of the team's notes,
    Prokop/docs/PLANNER_EXPERIMENTS.md in the repository).

    Attributes:
        camera: The CameraPhaseTracker.
        model: The fitted turntable model.
        speed_sd: Sd of the fitted speed [rad/s] after the freeze.
    """

    def __init__(self, camera, model: TurntableModel, speed_sd: float = 0.0) -> None:
        """Wrap the camera tracker; the fitted model takes over at the freeze."""
        self.camera, self.model, self.speed_sd = camera, model, speed_sd
        self._frozen: PhaseEstimate | None = None

    def estimate(self) -> PhaseEstimate:
        """Return the camera's estimate, or after the freeze the frozen anchor.

        The frozen anchor predicts the fitted model's rotation from the camera's last
        angle (PhaseEstimate.predict), with its uncertainty growing from there.
        """
        return self._frozen if self._frozen is not None else self.camera.estimate()

    def freeze(self) -> PhaseEstimate:
        """Switch to the model and stop the camera.

        Returns:
            The camera's last estimate (PhaseEstimate), the model's new anchor.
        """
        est = self.camera.estimate()
        self._frozen = PhaseEstimate(
            t=est.t, theta=est.theta, omega=self.model.direction * self.model.omega,
            covariance=np.diag([est.covariance[0, 0], self.speed_sd ** 2]))
        self.camera.__exit__(None, None, None)  # stops the camera thread
        return est


class FreezingExecutor(Executor):
    """Executor that freezes a FreezingTracker LEAD before the traversal starts.

    The freeze happens at the start of the final wait, unconditionally (stopping the
    camera waits for the grab in progress, up to 0.2 s: done at the start it would
    delay step 0). Freezing only if the re-estimated start was within LEAD + 0.05 s
    was skipped when the estimate jumped as the markers were lost and found: the
    traversal then ran on the live camera tracker and aborted on its uncertainty
    (batch seed 5).

    Attributes:
        no_traversal: ``--stop-before-traversal``: approach, wait, then back to q_home.
        t_ready: When the wait for the start angle began [s], or None.
        t_go: The traversal's start [s], or None.
        approach_s: The approach's measured duration [s], or None.
    """

    no_traversal = False  # --stop-before-traversal: approach, wait, then back to q_home
    t_ready = t_go = approach_s = None  # the timeline, for phase 3's timing check
    announce = print  # the brief output (self.log: the details)
    plan_number: int | None = None  # phase 2's number of the plan, for the brief output
    GUARD_EVERY = 0.5  # s, how often the wait checks that the robot was not stopped

    def _guarded_sleep_until(self, t: float) -> None:
        """Sleep until t [s], checking every GUARD_EVERY that the robot was not stopped.

        Raises:
            RobotStopped: The real robot's control unit reports it stopped.
        """
        while True:
            check_stopped(self.robot)
            dt = t - self.clock()
            if dt <= 0:
                return
            self.sleep(min(dt, self.GUARD_EVERY))

    def run(self) -> ExecutionResult:
        """Run the execution; with no_traversal: the approach, the wait, back to q_home.

        Returns:
            The result (with no_traversal: success once back at q_home).
        """
        if not self.no_traversal:
            return super().run()
        if not self.plan.feasible:
            return ExecutionResult(False, f"unreachable: {self.plan.reason}")
        self.t_attempt = self.clock()
        self.robot.set_speed_relative(self.plan.speed)
        self.approach()
        self.wait_for_phase()
        # Back the way it came: the approach is clear of the whole turn's swept volume,
        # so are the same moves in reverse (straight joint moves through the same poses).
        self.log("--stop-before-traversal: no traversal; back along the approach to q_home")
        for q in reversed([np.asarray(q) for q in self.plan.approach]):
            self.robot.move_to_q(q)
        self.robot.move_to_q(self.robot.q_home)
        self.robot.wait_for_motion_stop()
        return ExecutionResult(True, "stopped before the traversal", t_end=self.clock())

    def approach(self) -> None:
        """Run the approach, timed against the timing model phase 2's prediction uses.

        Logged to set EXEC_OVERHEAD from the lab runs: phase 3's time before the wait is
        the camera's start-up (logged by execute_attempt) plus this.
        """
        path = [np.asarray(self.robot.get_q())] + [np.asarray(q) for q in self.plan.approach] \
            + [np.asarray(self.plan.q_start)]
        model_s = self.timing.path_duration(path)
        t0 = self.clock()
        super().approach()
        self.approach_s = self.clock() - t0
        self.log(f"approach: {self.approach_s:.2f} s ({len(path) - 1} moves; the timing "
                 f"model {model_s:.2f} s)")

    def wait_for_phase(self) -> float:
        """Wait for the start angle, recording when the wait began and the start.

        Returns:
            The start time of the traversal [s].
        """
        self.t_ready = self.clock()
        t_go = self.wait_for_phase_inner()
        self.t_go = t_go
        return t_go

    def wait_for_phase_inner(self) -> float:
        """Wait until the start (another turn for a fresh angle if stale), then freeze the tracker.

        Returns:
            The start time of the traversal [s], from the frozen model.
        """
        t_go = self.next_start_time(self.clock() + LEAD)
        self.log(f"Waiting {t_go - self.clock():.1f} s for the turntable phase")
        name = f"Plan {self.plan_number}" if self.plan_number is not None else "The plan"
        self.announce(f"{name} picked: waiting {t_go - self.clock():.1f} s for the turntable, "
                      f"expected traversal {float(self.plan.steps[-1].t_rel):.1f} s")
        self._guarded_sleep_until(t_go - LEAD)
        t_go = self._wait_for_fresh_angle(t_go)
        if isinstance(self.tracker, FreezingTracker):
            est = self.tracker.freeze()
            sd0 = np.rad2deg(np.sqrt(est.covariance[0, 0]))
            self.log(f"camera tracker stopped for the traversal: the fitted model from its "
                     f"last angle ({self.clock() - est.t:.2f} s old, sd {sd0:.2f} deg, speed "
                     f"sd {np.rad2deg(self.tracker.speed_sd):.3f} deg/s)")
        t_go = self.next_start_time(self.clock() + 0.5 * LEAD)  # from the frozen model
        self._sleep_until(t_go - self.compute_budget)  # step 0 is solved before t_go
        return t_go

    def _wait_for_fresh_angle(self, t_go: float) -> float:
        """Wait up to STALE_EXTRA_TURNS more turns while the camera's last angle is stale.

        A stale last angle means the markers were hidden before the start (at the lab on
        2026-11-27 up to 11 s old, the runs with the largest phase errors). Another turn
        is waited only if the attempt still ends in time; the waiting pose is clear of
        the whole turn's swept volume.

        Args:
            t_go: The planned start of the traversal [s].

        Returns:
            The start time [s], a turn later per turn waited.
        """
        for _ in range(STALE_EXTRA_TURNS):
            if not isinstance(self.tracker, FreezingTracker):
                break
            est = self.tracker.camera.estimate()
            age = self.clock() - est.t
            if age <= STALE_LIMIT:
                break
            later = self.next_start_time(t_go + 1.0)
            traversal = float(self.plan.steps[-1].t_rel)
            if self.deadline is not None and later + traversal > self.deadline - TIME_MARGIN:
                self.announce(f"camera tracker: its last angle is {age:.1f} s old (> {STALE_LIMIT:g} s), "
                              f"but another turn would end too late: going on it")
                break
            self.announce(f"camera tracker: its last angle is {age:.1f} s old (> {STALE_LIMIT:g} s): "
                          f"waiting one more turn ({later - self.clock():.1f} s) for a fresh one")
            t_go = later
            self._guarded_sleep_until(t_go - LEAD)
        return t_go


def start_camera_tracker(robot, model: TurntableModel, calibration: Homography):
    """Start the CameraPhaseTracker on the fitted model (its thread grabbing).

    run_solver starts it right after perception, so that it is ready by the execution:
    its start-up (confirming the rotation in new images: up to its 15 s timeout when the
    markers are hidden) was the largest and least predictable part of phase 3's time
    before the wait (lab, 2026-11-27). The camera and the robot are idle while planning
    runs in the worker processes.

    Args:
        robot: The robot interface (grab_image, camera_delay).
        model: The fitted turntable model.
        calibration: The camera calibration.

    Returns:
        The running CameraPhaseTracker (stop it with ``__exit__``).
    """
    from perception.advanced_aruco import AdvancedArucoFinder
    from perception.camera_phase_tracker import CameraPhaseTracker
    camera = CameraPhaseTracker(AdvancedArucoFinder(ArucoBlockDetector(), calibration, model),
                                robot.grab_image, robot.camera_delay)
    camera.__enter__()
    return camera


@dataclass
class TrackerSet:
    """Phase 3's trackers.

    Attributes:
        tracker: The phase tracker the executor uses.
        camera: The camera tracker behind it, or None.
        watch_stop: The event that stops the lost/found watcher, or None.
    """

    tracker: object
    camera: object | None
    watch_stop: threading.Event | None


def make_tracker(robot, model: TurntableModel, tracker_kind: str, calibration, camera,
                 log: Log, record: dict, speed_sd: float = 0.0) -> TrackerSet:
    """Set up phase 3's tracker: the camera tracker or the fitted model alone.

    The camera tracker is waited for until ready, watched for lost markers and frozen
    for the traversal.

    Args:
        robot: The robot interface.
        model: The fitted turntable model.
        tracker_kind: "camera" or anything else for the fitted model alone.
        calibration: The camera calibration (to start the camera tracker).
        camera: A camera tracker already running, or None to start one here.
        log: The run's log.
        record: The phase's record (the camera's wait is recorded).
        speed_sd: Sd of the fitted speed [rad/s] for the frozen tracker.

    Returns:
        The trackers.

    Raises:
        PhaseFailed: The camera tracker did not confirm the rotation in time.
    """
    if tracker_kind != "camera":
        log.detail("P3.1: tracker = ModelTracker(fitted model)  [no updates]")
        return TrackerSet(ModelTracker(model), None, None)
    log.detail("P3.1: tracker = CameraPhaseTracker (Vojtech): measures the base while it works"
        + (" (running since the end of perception)" if camera is not None else ""))
    if camera is None:
        camera = start_camera_tracker(robot, model, calibration)
    t_wait = time.monotonic()
    if not camera.wait_ready(timeout=CAMERA_READY_TIMEOUT):
        camera.__exit__(None, None, None)
        raise PhaseFailed("camera tracker: no confirmed rotation within 15 s")
    record["camera_ready_wait_s"] = round(time.monotonic() - t_wait, 2)
    log.detail(f"  camera tracker ready (waited {time.monotonic() - t_wait:.2f} s for it here)")
    watch_stop = threading.Event()
    threading.Thread(target=watch_tracker, args=(camera, watch_stop, log.detail), daemon=True).start()
    return TrackerSet(FreezingTracker(camera, model, speed_sd), camera, watch_stop)


def execute_attempt(robot, model: TurntableModel, plan: Plan, path: PuzzlePath, log: Log,
                    truth, record: dict, tracker_kind: str = "fitted",
                    calibration: Homography | None = None, out: Path | None = None,
                    t_base: float = 0.0, camera=None, prediction: Prediction | None = None,
                    no_traversal: bool = False) -> ExecutionResult:
    """Run phase 3: the executor with a tracker; then, on the simulator, the hoop vs the true puzzle.

    Args:
        robot: The robot interface.
        model: Phase 1's turntable model.
        plan: Phase 2's plan.
        path: The fine path along the wire (the simulator's judge).
        log: The run's log.
        truth: The simulator's Truth, or None on the real robot.
        record: The phase's record in the run summary.
        tracker_kind: "camera" or "fitted".
        calibration: The camera calibration (for the camera tracker).
        out: The run folder (diagnostics); default paths.RUNS.
        t_base: Monotonic time [s] the 120 s count from.
        camera: A CameraPhaseTracker already running (start_camera_tracker); else
            started here.
        prediction: Phase 2's timing of the plan: the timeline is checked against it
            (EXEC_OVERHEAD).
        no_traversal: ``--stop-before-traversal`` (approach, wait, back to q_home).

    Returns:
        The executor's result.

    Raises:
        PhaseFailed: The executor raised (e.g. a collision on the simulator) or did
            not succeed.
    """
    check_stopped(robot)  # e.g. the door opened or the e-stop pressed during planning
    probe = None
    if truth is not None:
        from simulation.diagnostics import ExecutionProbe
        probe = ExecutionProbe(robot, model, truth)
    trackers = make_tracker(robot, model, tracker_kind, calibration, camera, log, record,
                            plan.speed_sd or 0.0)
    if probe is not None:
        probe.watch(trackers.camera if trackers.camera is not None else trackers.tracker)
    executor = FreezingExecutor(robot, model, plan, trackers.tracker,
                                RobotTiming(robot, plan.speed), log=log.detail,
                                deadline=t_base + RUN_LIMIT)
    executor.no_traversal = no_traversal
    executor.announce = log
    executor.plan_number = prediction.plan_number if prediction is not None else None
    result = None
    try:
        result = executor.run()
        timeline_check(executor, prediction, t_base, log, record)
    except RobotStopped as error:  # the e-stop, the cell door: never a success
        record["robot_stopped"] = str(error)
        raise PhaseFailed(f"Robot stopped: {error}") from error
    except Exception as error:  # e.g. simulation.CollisionError
        record["collision"] = f"{type(error).__name__}: {error}"
        raise PhaseFailed(record["collision"]) from error
    finally:
        stop_and_report(robot, plan, path, result, executor, trackers, probe, truth,
                        no_traversal, out or paths.RUNS, log, record)
    log_result(result, t_base, no_traversal, log, record)
    if not result.success:
        raise PhaseFailed(f"executor: {result.reason}")
    return result


def stop_and_report(robot, plan: Plan, path: PuzzlePath, result, executor, trackers: TrackerSet,
                    probe, truth, no_traversal: bool, out: Path, log: Log, record: dict) -> None:
    """Stop the trackers after the execution, then, on the simulator, report the diagnostics.

    Args:
        robot: The robot interface.
        plan: The plan.
        path: The fine path along the wire.
        result: The executor's result, or None if it raised.
        executor: The executor.
        trackers: Phase 3's trackers.
        probe: The simulator's ExecutionProbe, or None.
        truth: The simulator's Truth, or None.
        no_traversal: No diagnostics without a traversal.
        out: The run folder (the report and execution.pkl go there).
        log: The run's log.
        record: The phase's record.
    """
    if probe is not None:
        probe.stop()
    if trackers.camera is not None:
        trackers.watch_stop.set()
        trackers.camera.__exit__(None, None, None)
    if probe is not None and not no_traversal:
        probe.report(robot, plan, result, log.detail, out)
        probe.dump(robot, plan, result, executor, out / "execution.pkl")
        log.detail(f"  saved for Prokop/experiments/execution_replay.py: {out / 'execution.pkl'}")
    if truth is not None and not no_traversal:
        from simulation.diagnostics import evaluate_traversal
        evaluate_traversal(robot, path, executor.t_attempt,
                           result.steps if result else [], truth, log, record)


def log_result(result: ExecutionResult, t_base: float, no_traversal: bool, log: Log,
               record: dict) -> None:
    """Log and record the execution's outcome and when it ended.

    Args:
        result: The executor's result.
        t_base: Monotonic time [s] the 120 s count from.
        no_traversal: Whether it was a run without the traversal.
        log: The run's log.
        record: The phase's record.
    """
    record.update(success=result.success, reason=result.reason, steps_sent=len(result.steps))
    if result.t_end is None:
        return
    total = result.t_end - t_base
    record["end_after_start_s"] = round(total, 1)
    if no_traversal:
        log(f"Time: back in q_home {total:.1f} s after the start (no traversal)")
    else:
        log(f"Time: the traversal ended {total:.1f} s after the start "
            f"({'within' if total <= RUN_LIMIT else 'OVER'} the {RUN_LIMIT:.0f} s limit)")


def timeline_check(executor, prediction: Prediction | None, t_base: float, log: Log,
                   record: dict) -> None:
    """Check phase 3's timeline against phase 2's prediction (logged and recorded).

    Compares the time before the wait beyond the modelled approach (what EXEC_OVERHEAD
    stands for) and the real start with the predicted one (a whole turn off means the
    start angle was missed).

    Args:
        executor: The FreezingExecutor after its run.
        prediction: Phase 2's prediction, or None (no check).
        t_base: Monotonic time [s] the 120 s count from.
        log: The run's log.
        record: The phase's record.
    """
    if prediction is None or executor.t_ready is None:
        return
    ready = executor.t_ready - t_base
    overhead = ready - prediction.made_at_s - prediction.approach_model_s
    record.update(ready_after_start_s=round(ready, 2), overhead_s=round(overhead, 2),
                  exec_overhead_assumed_s=EXEC_OVERHEAD,
                  approach_s=round(executor.approach_s, 2) if executor.approach_s else None,
                  approach_model_s=prediction.approach_model_s)
    text = (f"Timing: ready for the wait {ready:.1f} s after the start; since the prediction "
            f"{overhead:.2f} s beyond the modelled approach (EXEC_OVERHEAD assumes "
            f"{EXEC_OVERHEAD:g} s)")
    if executor.t_go is not None:
        start = executor.t_go - t_base - prediction.start_s
        record["start_vs_prediction_s"] = round(start, 2)
        text += f"; the start {start:+.1f} s against the prediction"
    log.detail(text)
