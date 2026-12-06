"""The station tools: checks and measurements on the real robot (--sim: on the simulator).

Lab tools, outside the attempt's three phases: they check and measure what the
solver assumes about the CRS93 station (the model's dimensions, the camera
calibration, the robot's timing, perception on the spinning turntable, the static
geometry) and write their results under final/results/lab/ (calibrations under
final/data/calibration/). None of them ever homes the robot: home it by hand first.

Modules:
    lab_session: The whole lab session, one step after the other, judged and recorded.
    lab_check: The single checks (dims, calibrate, timing, turntable, fov, waitpose,
        geometry, base, hoop, offset), one subcommand each.
    measure_command_delay: Measures COMMAND_DELAY with lab_check's timing chain and
        writes it into the config.
    log_motion: Records joint trajectories of short test moves (experiments E5, E6).
    analyze_motion: Fits the motion logs: the motion profile and the serial delays.
    camera_survey: Measures the camera: resolution, grab time, image delay (E7, E8).
    analyze_survey: Compares the hoop in a survey image with the camera model (E8).

A lab session:
    ``uv run final/lab/lab_session.py`` runs lab_check.py's checks in the order of
    the lab check guide (the team's notes Prokop/docs/LAB_CHECK_GUIDE.md in the
    repository): dims, calibrate, timing, turntable and fov, then the solver's dry
    run and the measurement of phase 3's overhead. Before each step it says what to
    set up and asks whether to run, skip or quit; each check runs as its own process
    (every motion asks the operator for Enter), its summary.json is judged against
    the guide's pass limits, and the session keeps report.md and session.json in
    final/results/lab/session_<time>/ (``--resume`` goes on with the latest). The
    other checks of lab_check.py (waitpose, geometry, base, hoop, offset) are run by
    hand when a run's result needs explaining.
"""
