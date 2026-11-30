"""Phase 3: the executor with the camera tracker (frozen for the traversal), and its timing.

The camera tracker (Vojtech's CameraPhaseTracker) is started right after perception
(start_camera_tracker) so that it is ready by the execution; the executor freezes it
shortly before the traversal and goes on with the fitted model re-anchored on its last
angle (FreezingTracker / FreezingExecutor).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from common import paths
from common.attempt import (EXEC_OVERHEAD, RUN_LIMIT, STALE_EXTRA_TURNS, STALE_LIMIT,
                            TIME_MARGIN, TRACKER_LOST_AFTER)
from common.contracts import ModelTracker, Plan, Prediction, PuzzlePath, TurntableModel
from common.runlog import Log, PhaseFailed
from execution.executor import LEAD, ExecutionResult, Executor
from execution.timing import RobotTiming
from perception.aruco_block_detector import ArucoBlockDetector
from perception.homography import Homography

CAMERA_READY_TIMEOUT = 15.0  # s, the camera tracker must confirm the rotation within this


def watch_tracker(camera, stop, log=print) -> None:
    """Logs once when the camera tracker loses the markers (its latest measurement is
    older than TRACKER_LOST_AFTER: it predicts from the model) and once when it finds
    them again (CameraPhaseTracker itself is Vojtech's code and is not changed)."""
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
    """The camera tracker until the traversal starts, then the fitted model re-anchored
    on the tracker's last angle (the user: over a few seconds of traversal the model
    alone is accurate enough).

    freeze() stops the camera: nothing needs images during the traversal, so the
    robot's commands do not compete with camera grabs (on the simulator they share one
    link; on the real robot a grab could hold up the interpreter), and late images
    cannot pull the angle off (docs/PLANNER_EXPERIMENTS.md 9.6).
    """

    def __init__(self, camera, model: TurntableModel) -> None:
        """The camera tracker until the freeze, the fitted model after it."""
        self.camera, self.model = camera, model
        self._frozen: ModelTracker | None = None

    def estimate(self):
        """The camera's estimate, or the frozen model's after the freeze."""
        return self._frozen.estimate() if self._frozen is not None else self.camera.estimate()

    def freeze(self):
        """Switches to the model; returns the camera's last estimate."""
        est = self.camera.estimate()
        self._frozen = ModelTracker(replace(self.model, theta_ref=est.theta, t_ref=est.t))
        self.camera.__exit__(None, None, None)  # stops the camera thread
        return est


class FreezingExecutor(Executor):
    """Executor that freezes a FreezingTracker LEAD before the traversal starts, at the
    start of the final wait, unconditionally (stopping the camera waits for the grab in
    progress, up to 0.2 s: done at the start would delay step 0). An earlier version
    froze only if the re-estimated start was within LEAD + 0.05 s, which an estimate
    jumping when the markers were lost and found skipped: the traversal then ran on
    the live camera tracker and aborted on its uncertainty (batch seed 5)."""

    no_traversal = False  # --stop-before-traversal: approach, wait, then back to q_home
    t_ready = t_go = approach_s = None  # the timeline, for phase 3's timing check

    def run(self) -> ExecutionResult:
        """The execution; with no_traversal: the approach, the wait, back to q_home."""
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
        """The approach, timed against the model predicted_end uses (to set EXEC_OVERHEAD
        from the lab runs: phase 3's time before the wait = the camera's start-up, logged
        by execute_attempt, + this)."""
        path = [np.asarray(self.robot.get_q())] + [np.asarray(q) for q in self.plan.approach] \
            + [np.asarray(self.plan.q_start)]
        model_s = self.timing.path_duration(path)
        t0 = self.clock()
        super().approach()
        self.approach_s = self.clock() - t0
        self.log(f"approach: {self.approach_s:.2f} s ({len(path) - 1} moves; the timing "
                 f"model {model_s:.2f} s)")

    def wait_for_phase(self) -> float:
        """Waits for the start angle, recording when it was ready and the start."""
        self.t_ready = self.clock()
        t_go = self.wait_for_phase_inner()
        self.t_go = t_go
        return t_go

    def wait_for_phase_inner(self) -> float:
        """Waits until the start, a fresh angle if stale, then freezes the tracker."""
        t_go = self.next_start_time(self.clock() + LEAD)
        self.log(f"Waiting {t_go - self.clock():.1f} s for the turntable phase")
        self._sleep_until(t_go - LEAD)
        t_go = self._wait_for_fresh_angle(t_go)
        if isinstance(self.tracker, FreezingTracker):
            est = self.tracker.freeze()
            self.log(f"camera tracker stopped for the traversal: the fitted model from its "
                     f"last angle ({self.clock() - est.t:.2f} s old)")
        t_go = self.next_start_time(self.clock() + 0.5 * LEAD)  # from the frozen model
        self._sleep_until(t_go - self.compute_budget)  # step 0 is solved before t_go
        return t_go

    def _wait_for_fresh_angle(self, t_go: float) -> float:
        """A stale last angle (the markers hidden before the start; lab 2026-11-27: up to
        11 s old, the runs with the largest phase errors): wait another turn for a
        fresh one if the attempt still ends in time (user, 2026-11-28); the waiting
        pose is clear of the whole turn's swept volume. Returns the start time."""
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
                self.log(f"camera tracker: its last angle is {age:.1f} s old (> {STALE_LIMIT:g} s), "
                         f"but another turn would end too late: going on it")
                break
            self.log(f"camera tracker: its last angle is {age:.1f} s old (> {STALE_LIMIT:g} s): "
                     f"waiting one more turn ({later - self.clock():.1f} s) for a fresh one")
            t_go = later
            self._sleep_until(t_go - LEAD)
        return t_go


def start_camera_tracker(robot, model: TurntableModel, calibration: Homography):
    """Vojtech's CameraPhaseTracker on the fitted model, started (its thread grabbing).

    run_solver starts it right after perception, so that it is ready by the execution:
    its start-up (confirming the rotation in new images: up to its 15 s timeout when the
    markers are hidden) was the largest and least predictable part of phase 3's time
    before the wait (lab 2026-11-27; user, 2026-11-28). The camera and the robot are
    idle while planning runs in the worker processes."""
    from perception.advanced_aruco import AdvancedArucoFinder
    from perception.camera_phase_tracker import CameraPhaseTracker
    camera = CameraPhaseTracker(AdvancedArucoFinder(ArucoBlockDetector(), calibration, model),
                                robot.grab_image, robot.camera_delay)
    camera.__enter__()
    return camera


@dataclass
class TrackerSet:
    """Phase 3's phase tracker, the camera tracker behind it (or None) and the event
    that stops the lost/found watcher (or None)."""

    tracker: object
    camera: object | None
    watch_stop: threading.Event | None


def make_tracker(robot, model: TurntableModel, tracker_kind: str, calibration, camera,
                 log: Log, record: dict) -> TrackerSet:
    """The camera tracker (waited for until ready, watched for lost markers, frozen for
    the traversal) or the fitted model alone."""
    if tracker_kind != "camera":
        log("P3.1: tracker = ModelTracker(fitted model)  [no updates]")
        return TrackerSet(ModelTracker(model), None, None)
    log("P3.1: tracker = CameraPhaseTracker (Vojtech): measures the base while it works"
        + (" (running since the end of perception)" if camera is not None else ""))
    if camera is None:
        camera = start_camera_tracker(robot, model, calibration)
    t_wait = time.monotonic()
    if not camera.wait_ready(timeout=CAMERA_READY_TIMEOUT):
        camera.__exit__(None, None, None)
        raise PhaseFailed("camera tracker: no confirmed rotation within 15 s")
    record["camera_ready_wait_s"] = round(time.monotonic() - t_wait, 2)
    log(f"  camera tracker ready (waited {time.monotonic() - t_wait:.2f} s for it here)")
    watch_stop = threading.Event()
    threading.Thread(target=watch_tracker, args=(camera, watch_stop, log), daemon=True).start()
    return TrackerSet(FreezingTracker(camera, model), camera, watch_stop)


def execute_attempt(robot, model: TurntableModel, plan: Plan, path: PuzzlePath, log: Log,
                    truth, record: dict, tracker_kind: str = "fitted",
                    calibration: Homography | None = None, out: Path | None = None,
                    t_base: float = 0.0, camera=None, prediction: Prediction | None = None,
                    no_traversal: bool = False) -> ExecutionResult:
    """Executor with a tracker; then, on the simulator, the hoop vs the true puzzle.

    camera: a CameraPhaseTracker already running (start_camera_tracker); else started here.
    prediction: phase 2's timing of the plan: the timeline is checked against it
    (EXEC_OVERHEAD).
    no_traversal: --stop-before-traversal (approach, wait, back to q_home)."""
    probe = None
    if truth is not None:
        from simulation.diagnostics import ExecutionProbe
        probe = ExecutionProbe(robot, model, truth)
    trackers = make_tracker(robot, model, tracker_kind, calibration, camera, log, record)
    if probe is not None:
        probe.watch(trackers.camera if trackers.camera is not None else trackers.tracker)
    executor = FreezingExecutor(robot, model, plan, trackers.tracker,
                                RobotTiming(robot, plan.speed), log=log,
                                deadline=t_base + RUN_LIMIT)
    executor.no_traversal = no_traversal
    result = None
    try:
        result = executor.run()
        timeline_check(executor, prediction, t_base, log, record)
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
    """After the execution: the trackers stopped, then on the simulator the diagnostics."""
    if probe is not None:
        probe.stop()
    if trackers.camera is not None:
        trackers.watch_stop.set()
        trackers.camera.__exit__(None, None, None)
    if probe is not None and not no_traversal:
        probe.report(robot, plan, result, log, out)
        probe.dump(robot, plan, result, executor, out / "execution.pkl")
        log(f"  saved for experiments/execution_replay.py: {out / 'execution.pkl'}")
    if truth is not None and not no_traversal:
        from simulation.diagnostics import evaluate_traversal
        evaluate_traversal(robot, path, executor.t_attempt,
                           result.steps if result else [], truth, log, record)


def log_result(result: ExecutionResult, t_base: float, no_traversal: bool, log: Log,
               record: dict) -> None:
    """The execution's outcome and when it ended, logged and recorded."""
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
    """Phase 3's timeline against phase 2's prediction: the time before the wait beyond
    the modelled approach (what EXEC_OVERHEAD stands for) and the real start vs the
    predicted one (a whole turn = the start angle missed)."""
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
    log(text)
