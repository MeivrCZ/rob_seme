"""Phase 3 of an attempt: the execution of the plan while the turntable spins.

Modules:

- ``execute_attempt``: phase 3 (the camera tracker frozen for the traversal, the timing check).
- ``executor``: sends the plan's steps just in time, corrected for the rotation.
- ``timing``: the robot's timing model (coordinated trapezoidal moves, delays, blending).
- ``correction``: the target turned with the turntable (numerical IK).
"""
