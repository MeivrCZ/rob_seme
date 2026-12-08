"""Detects that the real robot was stopped (e-stop, cell door, power off), so the run fails.

ctu_crs hides it: ``CRSRobot.wait_for_motion_stop()`` calls the control unit's
``wait_ready()``, which returns False when the unit answers "FAIL!" (a stopped arm), but
discards that value, so after an e-stop the code just goes on as if the move had
finished. The unit's status word (the "ST" query, what ``in_motion()`` reads through
``check_ready()``) has the bits for it:

    0x8      error
    0x10000  arm power is off   (e-stop, the cell door)
    0x20000  motion stop

GuardedRobot wraps the real robot: its ``wait_for_motion_stop()`` raises RobotStopped on
"FAIL!" or on any of these bits, and ``check_stopped()`` does the status check alone (a
query of ~10 ms on the serial line; the executor calls it while it waits for the
turntable, not between the traversal's steps, whose timing it would shift). Everything
else is passed through to the wrapped robot. The simulator is not wrapped.
"""

from __future__ import annotations

STATUS_BITS = {0x8: "error", 0x10000: "arm power is off (e-stop or the cell door?)",
               0x20000: "motion stop"}


class RobotStopped(RuntimeError):
    """The control unit reports the arm stopped: the attempt cannot go on."""


def status_problems(status: int) -> list[str]:
    """Return what the control unit's status word reports as wrong (empty: all fine)."""
    return [text for bit, text in STATUS_BITS.items() if status & bit]


class GuardedRobot:
    """A real ctu_crs robot whose stops are detected (see the module docstring).

    Attributes:
        robot: The wrapped ctu_crs robot.
    """

    def __init__(self, robot) -> None:
        """Wrap ``robot`` (a ctu_crs CRSRobot, initialised)."""
        object.__setattr__(self, "robot", robot)

    def __getattr__(self, name):
        return getattr(self.robot, name)

    def __setattr__(self, name, value) -> None:
        setattr(self.robot, name, value)

    def check_stopped(self) -> None:
        """Raise RobotStopped if the control unit's status shows the arm stopped."""
        problems = status_problems(int(self.robot._mars.query("ST")))
        if problems:
            raise RobotStopped("the robot was stopped: " + ", ".join(problems))

    def wait_for_motion_stop(self) -> None:
        """Wait until the motion ends; raise RobotStopped if it ended by a stop."""
        if not self.robot._mars.wait_ready():
            self.check_stopped()  # the reason, if the status has it
            raise RobotStopped("the robot was stopped: the control unit answered FAIL")
        self.check_stopped()


def check_stopped(robot) -> None:
    """Raise RobotStopped if ``robot`` is a GuardedRobot whose arm was stopped (else nothing)."""
    if isinstance(robot, GuardedRobot):
        robot.check_stopped()
