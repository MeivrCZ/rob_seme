"""Safety margins from the run's uncertainties (k standard deviations).

Phase 2 (planning): planning.plan_attempt turns phase 1's orbit fit into these margins
before planning. The planner's margins used to be fixed guesses (the hoop 3 mm from the puzzle, no
room at the joint limits). Now they follow from what the run measured:

* the turntable's angle at execution: the camera tracker's phase sd when it is
  frozen (PHASE_SD: one marker, the worse case; not known yet when planning), and
  the drift of the fitted speed over the traversal (its sd from the orbit fit's yaw
  residuals and the spread of the measurement times);
* the turntable's position: the orbit fit's position residual;
* the camera calibration: its error on its held-out points (lab 2026-11-27: 1.24 mm);
  the orbit fit's residual is only the scatter, a calibration error shifts every
  measurement alike;
* the turntable's uneven turn: its regulator jerks on part of the turn (lab
  2026-11-27), a phase error the constant-speed model does not have; the whole-turn
  fit's yaw residual is that deviation, used as a phase sd;
* the dimensions, measured with a 1 mm tape: each a uniform rounding error, sd
  1/sqrt(12) mm; DIMENSION_PARTS of them add up between the hoop
  and the puzzle (turntable, base, bar, robot position).

Margins, with K_SIGMA = 2 (about 95 % per check if the errors are normal):

* hoop against the puzzle: K * sqrt(sd_xy^2 + sd_cal^2 + (reach * sd_angle)^2 + sd_dim^2),
  sd_angle = sqrt(PHASE_SD^2 + (sd_omega * traversal)^2 + yaw_rmse^2),
  reach = how far the task reaches from the turntable axis (the worst point);
* joint limits: every configuration of the plan keeps K * sd_angle * JOINT_GAIN +
  LIMIT_RESERVE from its limits, so that the executor's correction (the target turned
  by up to K * sd_angle; up to JOINT_GAIN degrees of joint per degree, from the runs)
  never runs into a limit.

Example:
    ::

        margins = Margins.from_fit(fit, measurements, reach=scene.task_reach(0.0))
        scene = SoftScene(model, hoop_puzzle_margin=margins.hoop_puzzle)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

K_SIGMA = 2.0  # standard deviations per margin (about 95 % per check for normal errors)
DIMENSION_SD = 0.001 / np.sqrt(12)  # m, one tape-measured dimension (1 mm rounding)
DIMENSION_PARTS = 4  # turntable, base, bar, robot position
DIMENSION_SD_TOTAL = np.sqrt(DIMENSION_PARTS) * DIMENSION_SD  # m, in quadrature
PHASE_SD = np.deg2rad(0.8)  # rad, the camera tracker with one marker (0.4 deg with two)
# Floor under the fitted speed's sd: the stopwatch measurement of the period (experiment
# E3 in the team's notes, Prokop/docs/EXPERIMENTS.md in the repository): T = 28 s read
# to 0.1 s (uniform, sd 0.1/sqrt(3) s) and the start/end mark to 4 deg (sd 4/sqrt(12) deg); omega = (2 pi + d_theta) / T, so
# sd = sqrt((sd_theta / T)^2 + (2 pi sd_T / T^2)^2) = 0.049 deg/s.
STOPWATCH_PERIOD, STOPWATCH_T_SD, STOPWATCH_ANGLE_SD = 28.0, 0.1 / np.sqrt(3), np.deg2rad(4.0) / np.sqrt(12)
MIN_OMEGA_SD = float(np.hypot(STOPWATCH_ANGLE_SD / STOPWATCH_PERIOD,
                              2 * np.pi * STOPWATCH_T_SD / STOPWATCH_PERIOD ** 2))  # rad/s
TRAVERSAL_GUESS = 12.0  # s, the longest traversals seen (the drift after the freeze)
JOINT_GAIN = 2.0  # deg of joint per deg of correction, at most (executor runs)
LIMIT_RESERVE = np.deg2rad(2.0)  # rad, fixed room at the joint limits on top of the k-sigma part
MIN_HOOP_PUZZLE = 0.003  # m, never below the old fixed margin


@dataclass
class Margins:
    """The margins and where they come from.

    Attributes:
        hoop_puzzle: Margin of the hoop against the puzzle [m].
        joint_limit: Room every configuration keeps from the joint limits [rad].
        sd_angle: Sd of the turntable's angle at execution (phase, drift over the
            traversal, uneven turn) [rad].
        sd_xy: The orbit fit's position residual [m].
        sd_omega: Sd of the fitted speed [rad/s].
        reach: Largest distance of the task from the turntable axis [m].
        sd_calibration: The camera calibration's error [m].
        sd_uneven: The fit's yaw residual (the turntable's uneven turn) [rad].
    """

    hoop_puzzle: float
    joint_limit: float
    sd_angle: float
    sd_xy: float
    sd_omega: float
    reach: float
    sd_calibration: float = 0.0
    sd_uneven: float = 0.0

    @staticmethod
    def from_fit(xy_rmse: float, yaw_rmse: float, times: np.ndarray, reach: float,
                 traversal: float = TRAVERSAL_GUESS, calibration_sd: float = 0.0
                 ) -> "Margins":
        """Computes the margins from the orbit fit's residuals and its measurement times.

        Args:
            xy_rmse: Position residual of the fit [m].
            yaw_rmse: Orientation residual of the fit [rad].
            times: Capture times of the fitted measurements [s].
            reach: Largest distance of the task from the turntable axis [m].
            traversal: Time from the freeze to the end of the traversal [s].
            calibration_sd: The camera calibration's error (held-out RMS) [m].

        Returns:
            The margins (hoop-puzzle at least MIN_HOOP_PUZZLE).
        """
        t = np.asarray(times, float)
        spread = float(np.sum((t - t.mean()) ** 2))
        sd_omega = max(MIN_OMEGA_SD, yaw_rmse / np.sqrt(spread) if spread > 0 else np.inf)
        sd_angle = float(np.sqrt(PHASE_SD ** 2 + (sd_omega * traversal) ** 2 + yaw_rmse ** 2))
        sd_point = float(np.sqrt(xy_rmse ** 2 + calibration_sd ** 2 + (reach * sd_angle) ** 2))
        sd_total = float(np.hypot(sd_point, DIMENSION_SD_TOTAL))
        return Margins(hoop_puzzle=max(MIN_HOOP_PUZZLE, K_SIGMA * sd_total),
                       joint_limit=K_SIGMA * sd_angle * JOINT_GAIN + LIMIT_RESERVE,
                       sd_angle=sd_angle, sd_xy=float(xy_rmse), sd_omega=float(sd_omega),
                       reach=float(reach), sd_calibration=float(calibration_sd),
                       sd_uneven=float(yaw_rmse))

    def describe(self) -> str:
        """Describes the margins and where they come from, in one line (for the log)."""
        return (f"hoop-puzzle {1000 * self.hoop_puzzle:.1f} mm, joint limits "
                f"{np.rad2deg(self.joint_limit):.1f} deg (k = {K_SIGMA:g}: angle sd "
                f"{np.rad2deg(self.sd_angle):.2f} deg incl. speed sd "
                f"{np.rad2deg(self.sd_omega):.3f} deg/s over {TRAVERSAL_GUESS:.0f} s and uneven "
                f"turn {np.rad2deg(self.sd_uneven):.2f} deg, position sd "
                f"{1000 * self.sd_xy:.2f} mm, calibration {1000 * self.sd_calibration:.2f} mm, reach {1000 * self.reach:.0f} mm, dimensions sd "
                f"{1000 * DIMENSION_SD_TOTAL:.2f} mm)")
