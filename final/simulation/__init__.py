"""The simulator: a drop-in for the real CRS93 station, and its viewer.

run_solver.py runs it unless ``--real`` is given; the pipeline sees only the robot
interface of ctu_crs.CRS93, the scene setup and the ground truth stay with the runner.

Modules:

- ``crs93_sim``: CRS93Sim, the simulated robot: motion, delays, camera, collision monitor.
- ``sim_process``: the simulator in its own process (SimProcess, RemoteCRS93).
- ``viewer``: the Viser scene viewer (SceneViewer) and the interactive model viewer.
- ``camera``: the camera model and the off-screen renderer of the scene.
- ``collision``: exact-mesh collision checks (ArmChecker, SceneCollider).
- ``diagnostics``: the simulator's truth and the diagnostics that judge a run against it.
- ``demo_sim``: smoke test of CRS93Sim (joint moves, a square traced by the flange).
- ``demo_camera``: showcase of the simulated camera (photos of the hoop and the turntable).
"""
