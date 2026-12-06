"""The attempt's time budget and thresholds, shared by run_solver.py and its phases.

The assignment counts 120 s from the program start to the hoop threaded and less
than 4 cm above the base. Phase 2 (planning.plan_attempt) keeps planning as long as a
plan could still end in time and queues the plans; phase 3 (execution.execute_attempt)
uses the stale/lost thresholds of the camera tracker. All times are in seconds.
"""

import numpy as np

from common.contracts import SPIN_PERIOD

RUN_LIMIT = 120.0  # s, program start -> hoop < 4 cm above the base, threaded (assignment)
# Planning goes on as long as a plan could still end in time: until RUN_LIMIT minus the
# least the rest can take (a short approach, no wait, a short traversal, the executor's
# overheads: tracker ready, LEAD, the step-0 compute budget); a plan counts only if
# its predicted end (with its real wait for its start angle) is within RUN_LIMIT.
APPROACH_MIN = 2.0  # s
TRAVERSAL_MIN = 4.0  # s
# s, phase 3's time before its wait beyond the modelled approach (camera tracker ready,
# the approach's settling, LEAD, the compute budget). It was 4 s while the camera tracker
# started in phase 3; started after perception it is ~0.6 s in the simulator
# (2026-11-28), so 1 s until the lab measures it (lab_session step 7,
# run_solver --stop-before-traversal).
EXEC_OVERHEAD = 1.0
TIME_MARGIN = 3.0  # s
# The prediction counts a start angle that comes round less than this after the predicted
# ready time as a turn later: phase 3 got ready 1-3 s later than predicted at the lab
# (2026-11-27; twice 7-11 s), and a start angle just missed costs a whole turn.
START_SLACK = 3.0  # s
# The plan queue (planning.plan_attempt.plan_queue):
QUEUE_LIMIT_NEAR = np.deg2rad(3.0)  # rad, a plan this close to a joint limit goes last
QUEUE_SINGULAR_NEAR = 0.010  # m, sigma_min below this: near a singularity (the lab's
#                               candidates were either 0.2-1 mm or 13-55 mm)
STALE_LIMIT = 2.0  # s, the camera tracker's last angle older than this at the freeze: stale
STALE_EXTRA_TURNS = 1  # turns waited at most for a fresh angle (if the attempt still ends in time)
# Perception watches a whole turn (at the lab on 2026-11-27, 10 images over 9 s gave
# periods of 27.89 and 28.70 s and the tracker drifted 0.06-0.26 deg/s from the fit;
# planning takes ~20 s on the station PC, so the time is there).
PERCEPTION_SPAN = SPIN_PERIOD  # s, from the first image to the last
FINAL_HEIGHT = 0.04  # m, success: hoop less than this above the base (assignment)
TRACKER_LOST_AFTER = 1.0  # s, age of the camera tracker's latest measurement that counts as lost
