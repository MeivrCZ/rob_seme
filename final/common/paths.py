"""Where final/'s files are: the models, the data, the outputs (one place for every path).

Shared by every phase, the simulator and the tools; no other module builds a path to a
file of final/ on its own.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # final/
MODELS = ROOT / "models"  # URDFs and their meshes
SOFT_MODELS = MODELS / "soft"  # the soft collision boxes (tools/fit_soft_boxes.py)
DATA = ROOT / "data"  # calibrations, measured dimensions, the reachability map
CALIBRATION_DIR = DATA / "calibration"  # camera calibrations (lab/lab_check.py calibrate)
MEASURED_DIMS = DATA / "measured_dims.json"  # the caliper values (lab/lab_session.py)
REACHABILITY_MAP = DATA / "reachability_map.npz"  # tools/build_reachability_map.py
RESULTS = ROOT / "results"  # everything the scripts write
RUNS = RESULTS / "runs"  # run_solver.py
LAB_RESULTS = RESULTS / "lab"  # lab/lab_check.py, lab/lab_session.py
MOTION_LOGS = RESULTS / "motion_logs"  # lab/log_motion.py
CAMERA_SURVEYS = RESULTS / "camera_survey"  # lab/camera_survey.py
DEMO_OUTPUT = RESULTS / "demo"  # simulation/demo_camera.py
HW_REPO = ROOT.parent / "ROB1-2025-hw-main"  # the hardware repo (tools/step2stl.py)
