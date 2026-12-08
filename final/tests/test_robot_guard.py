"""execution/robot_guard.py: a stopped real robot (e-stop, cell door) is detected, not
taken for a finished move (a fake control unit)."""
import pytest

from execution.robot_guard import GuardedRobot, RobotStopped, check_stopped


class FakeMars:
    def __init__(self, status=0, ready=True):
        self.status, self.ready = status, ready

    def query(self, name):
        assert name == "ST"
        return str(self.status)

    def wait_ready(self):
        return self.ready


class FakeRobot:
    def __init__(self, mars):
        self._mars, self.moves = mars, []

    def move_to_q(self, q):
        self.moves.append(q)


def test_a_normal_move_passes_and_the_rest_is_passed_through():
    robot = GuardedRobot(FakeRobot(FakeMars()))
    robot.move_to_q([0] * 6)
    robot.camera_delay = 0.1
    robot.wait_for_motion_stop()
    check_stopped(robot)
    assert robot.robot.moves == [[0] * 6] and robot.robot.camera_delay == 0.1


@pytest.mark.parametrize("status, ready, text", [
    (0x10000, False, "arm power is off"),   # e-stop / door: the wait answers FAIL
    (0x20000, True, "motion stop"),          # stopped, even if the wait said ready
    (0, False, "FAIL"),                      # FAIL without a status bit
])
def test_a_stop_raises(status, ready, text):
    robot = GuardedRobot(FakeRobot(FakeMars(status, ready)))
    with pytest.raises(RobotStopped, match=text):
        robot.wait_for_motion_stop()


def test_the_status_check_alone():
    robot = GuardedRobot(FakeRobot(FakeMars(0x8)))
    with pytest.raises(RobotStopped, match="error"):
        check_stopped(robot)
    check_stopped(FakeRobot(FakeMars(0x8)))  # not guarded (the simulator): no check
