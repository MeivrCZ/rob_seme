"""Offline generators of the models and data in final/models and final/data (not run by the solver).

Modules:
    robodk2urdf: the robot's URDF (crs93.urdf) and link meshes from the RoboDK file.
    step2stl: the STL meshes of the puzzles, base, adapter and hoop from STEP files.
    mesh_repair: rebuilds holey meshes into watertight solids (used by robodk2urdf).
    fit_soft_boxes: the planner's soft collision model (boxes) as models/soft/*.urdf.
    build_reachability_map: the reachability map of puzzle D's checkpoints (data/).
"""
