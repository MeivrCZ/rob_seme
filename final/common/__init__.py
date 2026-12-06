"""Shared by every phase of an attempt, the simulator and the lab tools.

Modules:

- ``contracts``: the data types handed between the phases (TurntableModel, Plan, ...) and fakes.
- ``attempt``: the attempt's time budget and thresholds (120 s, overheads, slack).
- ``paths``: where every file of final/ is (models, data, results).
- ``runlog``: the run's log, the phase wrapper and number formatting.
- ``fitted``: the lab-fitted corrections (``--fitted``), off by default.
- ``cell``: the robot cell (table, work area, cage, camera) as constants and meshes.
- ``placement``: the task scene (turntable, base, puzzle) and random placements.
- ``hoop_pose``: ring <-> flange, the orientation grid, flange targets.
- ``hoop_targets``: the hoop chain (flange -> ring) with validated SE(3) (reference, unused).
- ``ik``: IK: wrist-wrap variants, numerical refinement, the Jacobian, branch continuity.
- ``se3``: SE(3) logarithm, exponential, interpolation and rotations.
- ``turntable_chain``: the turntable + base + puzzle as a one-joint robot (URDF chain).
"""
