"""Phase 2 of an attempt: the plan for threading the hoop over the spinning puzzle.

Phase 2 takes the perceived turntable model (phase 1) and returns the plan that phase 3
executes. The robot can wait only before the wire (checkpoint 0), so the wire is planned
backwards in time: from several end angles of the turntable, one process each, the
planner starts with the ring in the stem and works back along the wire, by binary
subdivision, to a pose where the robot can wait clear of the volume the turning puzzle
sweeps; the turntable's angle there is the start angle. The plans that are predicted to
end within the attempt's time limit go into a priority queue (robust before fast) and
the first is taken, together with its approach from q_home to the waiting pose. All
collision checks use the soft collision model (boxes posed from the perceived model,
margins from the run's uncertainties), never the simulator's exact meshes.

Modules:

* `plan_attempt`: phase 2 itself (margins, reachability screen, time budget, the plan
  queue, the record of the chosen plan).
* `spinning`: the end angles planned in parallel, the plans scored and ordered.
* `backward`: the backward planner (binary subdivision along the wire in space and time).
* `static_planner`: the planner for a stopped turntable (RRT between checkpoints).
* `approach`: the move from q_home to the waiting pose, clear of the turning task.
* `moves`: moves timed by the robot's timing model and checked continuously.
* `soft_collision`: the soft collision model (boxes, separating-axis gaps, margins).
* `wire`: puzzle D's centreline, its checkpoints and the success condition at the end.
* `puzzle_path`: the hand-measured profile of puzzle D checked against its mesh (viewer, tests).
* `selection`: one configuration per checkpoint with the least joint travel (dynamic programming).
* `rrt`: the joint-space RRT with time-aware edges, and shortcutting.
* `reachability`: the precomputed reachability map, a quick screen at the start of phase 2.
* `uncertainty`: the safety margins from the run's measured uncertainties.
"""
