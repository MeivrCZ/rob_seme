"""Phase 1 (perception): camera images -> the turntable model; also the camera tracker of phase 3.

Modules:
    turntable_model: phase 1 itself (measure the base over a turn, fit the orbit) and
        the calibration helpers (its error, the simulator's exact calibration).
    turntable_orbit: the timed image series, base measurements and the orbit fit.
    aruco_block_detector: ArUco detection of the base's centre and angle in an image.
    advanced_aruco: the base in robot coordinates per frame, predicted when unseen.
    homography: the camera calibration (3x4 projection fitted from hoop images).
    camera_phase_tracker: the turntable's angle from live images (phase 3).
    hoop_detection: the calibration hoop in an image (the lab's automatic scan).
"""
