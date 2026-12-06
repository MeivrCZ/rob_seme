"""The solver's own (soft) collision model: boxes and the table plane.

Phase 2 (planning): every collision check of the planners. The exact meshes
(simulation/collision.py) are the simulator's ground truth; the algorithm uses this
model instead. All bodies are boxes fitted once to the
CAD (tools/fit_soft_boxes.py -> the soft URDFs models/soft/*_soft.urdf: the same
links and joints as the exact models, box collision elements only), every box
contains its piece of the body:

* the arm parts with the hoop (its ring as 36 sector boxes around the hole);
* the cell (cage walls, camera rail, post, camera) and the table (z <= TABLE_Z);
* the task, posed from the PERCEIVED TurntableModel: the turntable (in the
  intersection of two boxes), the base, and the puzzle's square bar.

Tests are dot products only. Box vs box: the largest gap over the 15
separating axes (3 + 3 face normals, 9 edge cross products), a LOWER BOUND on
their distance that is <= 0 exactly when they overlap. Box vs table: the
lowest corner (exact). A body in the intersection of boxes is at least as far
as the farthest of them.

Speed: the boxes form a hierarchy (enclosing boxes of whole parts, the
hoop's handle and ring quarters, the puzzle and its bend). A query tests the
enclosing boxes first and refines only the pairs closer than REFINE; the
result is a lower bound either way (an enclosing box contains its children).

Margins are subtracted from the distances: MARGIN for the arm against
everything, HOOP_PUZZLE_MARGIN (smaller: the ring has ~23 mm around the bar)
for the hoop against the puzzle, HOOP_BASE_MARGIN (larger) for the hoop against
the base and the puzzle's foot, SELF_MARGIN between arm parts. Joint
neighbours are never checked against each other (their boxes overlap by
construction; the joint limits keep them apart), nor the pairs in
SELF_EXCLUDED (cannot touch within the joint limits), nor the robot's base
link against the table (it stands in a cut-out).

Example:
    ::

        scene = SoftScene(model)                # contracts.TurntableModel
        c = scene.clearance(q, theta)           # SoftClearance
        c.distance, c.pair, c.self_gap          # m (margins subtracted), names
"""

from __future__ import annotations

import functools
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from common.cell import TABLE_Z
from common.placement import HOOP_MOUNT
from common.contracts import TurntableModel, _fixed_frames
from common.paths import SOFT_MODELS as MODELS

MARGIN = 0.010  # m, arm against the cell, table and task
HOOP_PUZZLE_MARGIN = 0.003  # m, hoop against the puzzle
# The hoop against the base and the puzzle's foot on it (at the lab on 2026-11-27 the
# real end poses came within a few mm of the base, and the base may count as the
# puzzle; the lab measured the base 2.4 mm higher than modelled, now in
# placement.BASE_FOAM).
HOOP_BASE_MARGIN = 0.015  # m
HOOP_BASE_OBSTACLES = ("puzzle_foot",)  # puzzle boxes on the base that get it too
SELF_MARGIN = 0.0  # m, between arm parts (the boxes are already larger)
REFINE = 0.02  # m, pairs closer than this (margin subtracted) are refined
# Non-neighbouring parts that cannot touch within the joint limits, not checked
# either: link 4 and link 6 stay >= 7.9 mm apart over the whole q5 x q6 range
# (exact meshes, 2026-11-25), but their boxes meet in most wrist poses.
SELF_EXCLUDED = {frozenset(("link4", "link6"))}
ARM_ORDER = ("base_link", "link1", "link2", "link3", "link4", "link5", "link6",
             "adapter", "hoop")  # joint neighbours are adjacent here
# restricted=True (planning): only the pairs that can touch. Measured (exact meshes,
# 24 000 random configurations within the joint limits minus 5.5 deg): the bare arm
# never touches itself; the only self-contact is the hoop against the robot's base
# (0.02 %). The puzzle, its base and the turntable can only be reached by the forearm
# onward in the work area; the cell walls by no configuration. The table stays for
# every moving link.
RESTRICTED_NEAR_TASK = {ARM_ORDER.index(x) for x in ("link4", "link5", "link6",
                                                    "adapter", "hoop")}
# The self pairs checked with restricted=True. The latter is needed near the task: with
# the hoop tilted back the soft boxes of the ring and the forearm touch (validated
# against the exact meshes: 4 of 4130 poses missed without it; the team's notes, Prokop/docs/PLANNER_EXPERIMENTS.md
# 9.11 in the repository).
RESTRICTED_SELF = (("hoop", "base_link"), ("hoop", "link4"))
# Only with the experiment switch analytic_ring=True (off by default, see
# planning.backward.ANALYTIC_RING): the hoop's ring (models/meshes/hoop.stl,
# hoop_center frame: the ring proper 29.9 .. 34.9 mm from the axis, z -6.6 .. 0; the
# handle joins at 64 .. 116 deg and stays boxes) as a torus, the bar (10 mm square) as
# a round bar of its half-diagonal.
RING_R = 0.0324  # m, the centre circle's radius
RING_CENTRE_Z = -0.0033  # m, along the ring's axis from hoop_center
RING_TUBE = float(np.hypot(0.0025, 0.0033))  # m, contains the 5.0 x 6.6 mm cross-section
BAR_RADIUS = 0.005 * float(np.sqrt(2.0))  # m, contains the square bar
BAR_STEP = 0.002  # m, the centreline sampled


def _origin(element: ET.Element | None) -> np.ndarray:
    """Returns the 4 x 4 pose of a URDF <origin xyz rpy> (R = Rz(yaw) Ry(pitch) Rx(roll)).

    Args:
        element: The <origin> element, or None (identity).
    """
    T = np.eye(4)
    if element is None:
        return T
    r, p, y = (float(v) for v in element.get("rpy", "0 0 0").split())
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    T[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    T[:3, 3] = [float(v) for v in element.get("xyz", "0 0 0").split()]
    return T


def read_soft_urdf(name: str) -> tuple[dict[str, list[dict]], list[dict]]:
    """Reads a soft URDF (models/soft/<name>.urdf): its boxes and joints.

    Args:
        name: The file's name without .urdf.

    Returns:
        The boxes by link ({"name", "T": pose in the link frame, "half": half
        extents [m]}) and the joints ({"name", "type", "parent", "child",
        "origin", "axis"}).
    """
    root = ET.parse(MODELS / f"{name}.urdf").getroot()
    boxes = {}
    for link in root.iter("link"):
        items = []
        for c in link.iter("collision"):
            size = np.array([float(v) for v in c.find("geometry/box").get("size").split()])
            items.append({"name": c.get("name"), "T": _origin(c.find("origin")),
                          "half": size / 2})
        boxes[link.get("name")] = items
    joints = [{"name": j.get("name"), "type": j.get("type"),
               "parent": j.find("parent").get("link"), "child": j.find("child").get("link"),
               "origin": _origin(j.find("origin")),
               "axis": np.array([float(v) for v in (j.find("axis").get("xyz") if j.find("axis")
                                                     is not None else "1 0 0").split()])}
              for j in root.iter("joint")]
    return boxes, joints


@functools.cache
def _data() -> dict:
    """Loads the soft model once: the robot chain, the arm boxes and the obstacles."""
    robot, chain = read_soft_urdf("crs93_soft")
    hoop, _ = read_soft_urdf("hoop_soft")
    arm = [{"part": link, "link": link, "boxes": items} for link, items in robot.items() if items]
    arm.append({"part": "hoop", "link": "adapter_front",
                "boxes": [dict(b, T=HOOP_MOUNT @ b["T"]) for b in hoop["hoop_link"]]})
    return {"table_z": TABLE_Z, "chain": chain, "arm": arm,
            "turntable": read_soft_urdf("turntable_soft")[0]["turntable_link"],
            "base": read_soft_urdf("base_soft")[0]["base_link"],
            "puzzle": read_soft_urdf("puzzle_D_soft")[0]["puzzle_D_link"],
            "cell": read_soft_urdf("cell_soft")[0]["cell"]}


def _rot(axis: np.ndarray, angle: float) -> np.ndarray:
    """Returns the rotation (4 x 4) about a unit axis by an angle [rad]."""
    x, y, z = axis
    c, s, C = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
    T = np.eye(4)
    T[:3, :3] = [[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                 [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                 [z * x * C - y * s, z * y * C + x * s, c + z * z * C]]
    return T


def link_frames(q: np.ndarray) -> dict[str, np.ndarray]:
    """Computes the frames of all robot links in the base frame (the soft URDF's chain).

    Args:
        q: Configuration [rad] (as ctu_crs).

    Returns:
        The 4 x 4 frames by link name.
    """
    frames = {"base_link": np.eye(4)}
    k = 0
    for j in _data()["chain"]:
        T = frames[j["parent"]] @ np.array(j["origin"])
        if j["type"] == "revolute":
            T = T @ _rot(np.array(j["axis"]), float(q[k]))
            k += 1
        frames[j["child"]] = T
    return frames


def bar_centreline(step: float | None = None) -> np.ndarray:
    """Samples the bar's centreline (puzzle frame), for the closed-form ring check.

    The wire from the open end (not the entry stretch in front of it) to the stem's
    foot (the stem continues below the planner's end point down to the pad).

    Args:
        step: Spacing of the points [m] (default BAR_STEP).

    Returns:
        The points (n, 3) [m].
    """
    from planning.wire import PAD_TOP_Z, segments
    step = BAR_STEP if step is None else step
    pts = []
    for seg in segments(0.0):
        n = max(1, int(np.ceil(seg.length / step)))
        pts += [seg.point(k / n) for k in range(n)]
    last = segments(0.0)[-1].point(1.0)
    n = max(1, int(np.ceil((last[2] - PAD_TOP_Z) / step)))
    pts += [np.array([last[0], last[1], last[2] - (last[2] - PAD_TOP_Z) * k / n])
            for k in range(n + 1)]
    return np.array(pts)


def _ring_frame_in_link(scene) -> tuple[str, np.ndarray]:
    """Finds the link the hoop moves with and hoop_center in that link's frame."""
    from ctu_crs import CRS93
    from common.hoop_pose import ring_in_flange
    k = int(np.flatnonzero(scene._arm_is_ring_node)[0])
    link = scene._links[scene.arm.frame[k]]
    q0 = np.zeros(6)
    X = np.linalg.inv(link_frames(q0)[link]) @ CRS93(tty_dev=None).fk(q0) @ ring_in_flange()
    return link, X


@dataclass
class Boxes:
    """A set of boxes.

    Attributes:
        c: Centres (n, 3) [m].
        R: Axes as columns (n, 3, 3).
        h: Half extents (n, 3) [m].
    """

    c: np.ndarray
    R: np.ndarray
    h: np.ndarray

    @staticmethod
    def of(items: list[dict], T: np.ndarray | list[np.ndarray]) -> "Boxes":
        """Poses boxes read from a soft URDF.

        Args:
            items: The boxes ({"T": pose in the link frame, "half"}).
            T: The link's pose (one for all), or one pose per box.

        Returns:
            The posed boxes.
        """
        Ts = [T] * len(items) if isinstance(T, np.ndarray) else T
        M = np.array([Ti @ np.array(b["T"]) for Ti, b in zip(Ts, items)])
        return Boxes(M[:, :3, 3], M[:, :3, :3], np.array([b["half"] for b in items]))

    def __len__(self) -> int:
        """Number of boxes."""
        return len(self.c)


def box_gaps(A: Boxes, B: Boxes, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """Computes separating-axis lower bounds of the distance of box pairs (A[ia], B[ib]).

    <= 0 exactly when the boxes overlap; otherwise at most their distance. Compiled
    with Numba when available (box_gaps_numpy otherwise): the query was dominated by
    NumPy's overhead on these small arrays (~10 pairs per call; the team's notes, Prokop/docs/PLANNER_EXPERIMENTS.md
    9.13 in the repository).

    Args:
        A, B: The boxes.
        ia, ib: The pairs' indices into A and B (P,).

    Returns:
        The gaps (P,) [m].
    """
    if _box_gaps_jit is None:
        return box_gaps_numpy(A, B, ia, ib)
    return _box_gaps_jit(A.c, A.R, A.h, B.c, B.R, B.h,
                         np.ascontiguousarray(ia, dtype=np.int64),
                         np.ascontiguousarray(ib, dtype=np.int64))


def box_gaps_numpy(A: Boxes, B: Boxes, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """Computes box_gaps in NumPy (the reference; the fallback without Numba)."""
    Ra, Rb = A.R[ia], B.R[ib]  # (P, 3, 3), axes as columns
    ha, hb = A.h[ia], B.h[ib]
    d = B.c[ib] - A.c[ia]  # (P, 3)
    at, bt = Ra.transpose(0, 2, 1), Rb.transpose(0, 2, 1)  # axes as rows
    # The 9 edge-pair axes, cross products written out: np.cross's axis handling cost
    # ~20 % of a clearance query on these small arrays (~10 pairs per call; the notes' 9.13).
    a0, a1, a2 = at[:, :, None, 0], at[:, :, None, 1], at[:, :, None, 2]  # (P, 3, 1)
    b0, b1, b2 = bt[:, None, :, 0], bt[:, None, :, 1], bt[:, None, :, 2]  # (P, 1, 3)
    cross = np.stack((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0),
                     axis=-1).reshape(-1, 9, 3)
    L = np.concatenate([at, bt, cross], axis=1)  # (P, 15, 3)
    norm = np.sqrt((L * L).sum(axis=2))
    valid = norm > 1e-9
    L = L / np.where(valid, norm, 1.0)[:, :, None]
    ra = (np.abs(L @ Ra) * ha[:, None, :]).sum(axis=2)  # (P, 15)
    rb = (np.abs(L @ Rb) * hb[:, None, :]).sum(axis=2)
    gap = np.abs((L @ d[:, :, None])[:, :, 0]) - ra - rb
    return np.where(valid, gap, -np.inf).max(axis=1)


def _make_box_gaps_jit():
    """Compiles the separating-axis test (Numba, cached on disk); None without Numba."""
    try:
        import numba
    except ImportError:
        return None

    @numba.njit(cache=True)
    def kernel(Ac, AR, Ah, Bc, BR, Bh, ia, ib):
        """The compiled separating-axis gaps of box pairs."""
        out = np.empty(len(ia))
        L = np.empty((15, 3))
        for p in range(len(ia)):
            a, b = ia[p], ib[p]
            dx, dy, dz = Bc[b, 0] - Ac[a, 0], Bc[b, 1] - Ac[a, 1], Bc[b, 2] - Ac[a, 2]
            for k in range(3):  # the 3 + 3 face axes (columns of the rotations)
                for m in range(3):
                    L[k, m] = AR[a, m, k]
                    L[3 + k, m] = BR[b, m, k]
            for i in range(3):  # the 9 edge-pair axes
                for j in range(3):
                    r = 6 + 3 * i + j
                    L[r, 0] = AR[a, 1, i] * BR[b, 2, j] - AR[a, 2, i] * BR[b, 1, j]
                    L[r, 1] = AR[a, 2, i] * BR[b, 0, j] - AR[a, 0, i] * BR[b, 2, j]
                    L[r, 2] = AR[a, 0, i] * BR[b, 1, j] - AR[a, 1, i] * BR[b, 0, j]
            best = -np.inf
            for r in range(15):
                n = np.sqrt(L[r, 0] ** 2 + L[r, 1] ** 2 + L[r, 2] ** 2)
                if n <= 1e-9:
                    continue  # parallel edges: no axis
                lx, ly, lz = L[r, 0] / n, L[r, 1] / n, L[r, 2] / n
                ra = 0.0
                rb = 0.0
                for k in range(3):
                    ra += abs(lx * AR[a, 0, k] + ly * AR[a, 1, k] + lz * AR[a, 2, k]) * Ah[a, k]
                    rb += abs(lx * BR[b, 0, k] + ly * BR[b, 1, k] + lz * BR[b, 2, k]) * Bh[b, k]
                g = abs(lx * dx + ly * dy + lz * dz) - ra - rb
                if g > best:
                    best = g
            out[p] = best
        return out

    return kernel


_box_gaps_jit = _make_box_gaps_jit()


def lowest_z(A: Boxes) -> np.ndarray:
    """Returns the lowest point (z) of every box [m] (exact)."""
    return A.c[:, 2] - np.einsum("nk,nk->n", np.abs(A.R[:, 2, :]), A.h)


@dataclass
class SoftClearance:
    """Result of SoftScene.clearance.

    Attributes:
        distance: Least distance of the arm to the cell, table and task with
            the margins subtracted [m] (<= 0: too close or touching).
        pair: The pair it belongs to (arm box, obstacle box).
        self_gap: Least gap between non-neighbouring arm parts, margin
            subtracted [m] (<= 0: they may touch).
        self_pair: Its pair.
        part_gaps: Per ARM_ORDER part its least gap to the scene [m] (inf: not
            checked), for the per-part step (moves.PER_PART_STEP).
    """

    distance: float
    pair: tuple[str, str]
    self_gap: float
    self_pair: tuple[str, str]
    part_gaps: np.ndarray | None = None

    @property
    def free(self) -> bool:
        """Whether neither the scene nor the arm itself is too close."""
        return self.distance > 0 and self.self_gap > 0


def enclosing_box(T: np.ndarray, half: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fits a box around boxes (along the principal axes of their corners).

    Args:
        T: The boxes' poses (k, 4, 4).
        half: Their half extents (k, 3) [m].

    Returns:
        The enclosing box's pose (4, 4) and half extents (3,) [m].
    """
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    corners = np.concatenate([Ti[:3, 3] + (signs * hi) @ Ti[:3, :3].T for Ti, hi in zip(T, half)])
    centre = corners.mean(axis=0)
    R = np.linalg.svd(corners - centre)[2].T  # principal axes as columns
    if np.linalg.det(R) < 0:
        R[:, 2] = -R[:, 2]
    local = (corners - centre) @ R
    lo, hi = local.min(axis=0), local.max(axis=0)
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, centre + R @ ((lo + hi) / 2)
    return out, (hi - lo) / 2 + 1e-6


class _Tree:
    """Boxes in a hierarchy: leaves first (the model's boxes), then enclosing nodes.

    Attributes:
        local: Each node's pose in its frame.
        half: Its half extents [m].
        frame: The index of the frame it moves with.
        children: Its children (empty for a leaf).
        name: Its name.
        tag: The arm: its part index (ARM_ORDER); the obstacles: its group name.
        internal: Whether it has children (after freeze()).
        size: The length of its half-extent vector [m] (after freeze()).
    """

    def __init__(self) -> None:
        """An empty box hierarchy."""
        self.local: list[np.ndarray] = []
        self.half: list[np.ndarray] = []
        self.frame: list[int] = []
        self.children: list[list[int]] = []
        self.name: list[str] = []
        self.tag: list = []

    def add(self, T, half, frame, name, tag, children=()) -> int:
        """Adds a box and returns its index.

        Args:
            T: Its pose in its frame.
            half: Its half extents [m].
            frame: The index of the frame it moves with.
            name: Its name.
            tag: Its part index (arm) or group name (obstacles).
            children: The nodes it encloses.
        """
        self.local.append(np.asarray(T, float))
        self.half.append(np.asarray(half, float))
        self.frame.append(frame)
        self.children.append(list(children))
        self.name.append(name)
        self.tag.append(tag)
        return len(self.name) - 1

    def group(self, nodes: list[int], name: str) -> int:
        """Adds a node enclosing the given nodes (all in one frame) and returns its index.

        Args:
            nodes: The nodes to enclose (one node: it is returned itself).
            name: The new node's name.
        """
        if len(nodes) == 1:
            return nodes[0]
        T, half = enclosing_box(np.array([self.local[k] for k in nodes]),
                                np.array([self.half[k] for k in nodes]))
        return self.add(T, half, self.frame[nodes[0]], name, self.tag[nodes[0]], nodes)

    def freeze(self) -> None:
        """Turns the lists into arrays once the hierarchy is complete."""
        self.local, self.half = np.array(self.local), np.array(self.half)
        self.frame, self.name = np.array(self.frame), np.array(self.name)
        self.internal = np.array([len(c) > 0 for c in self.children])
        self.size = np.linalg.norm(self.half, axis=1)


class SoftScene:
    """The soft model of the scene for one (perceived) turntable model.

    Attributes:
        model: The turntable model the task is posed from.
        table_z: Height of the table's top [m].
        margin: Margin of the arm against the cell, the table and the task [m].
        hoop_puzzle_margin: Margin of the hoop against the puzzle [m].
        hoop_base_margin: Margin of the hoop against the base and the puzzle's foot [m].
        self_margin: Margin between arm parts [m].
        arm, obs: The box hierarchies of the arm and of the obstacles.
        analytic_ring: Whether the ring against the bar is checked in closed form
            (an experiment switch, off by default).
        restricted: Whether only the pairs that can touch are checked.
    """

    def __init__(self, model: TurntableModel, margin: float = MARGIN,
                 hoop_puzzle_margin: float = HOOP_PUZZLE_MARGIN,
                 hoop_base_margin: float = HOOP_BASE_MARGIN,
                 self_margin: float = SELF_MARGIN, restricted: bool = False,
                 analytic_ring: bool = False) -> None:
        """Builds the soft model of the scene for a turntable model.

        Args:
            model: The (perceived) turntable model.
            margin: Margin of the arm against the cell, the table and the task [m].
            hoop_puzzle_margin: Margin of the hoop against the puzzle [m].
            hoop_base_margin: Margin of the hoop against the base and the foot [m].
            self_margin: Margin between arm parts [m].
            restricted: Check only the pairs that can touch (the planners use it).
            analytic_ring: The ring against the bar in closed form (experiment
                switch, see planning.backward.ANALYTIC_RING).
        """
        data = _data()
        self.model = model
        self.table_z = data["table_z"]
        self.margin, self.hoop_puzzle_margin = margin, hoop_puzzle_margin
        self.hoop_base_margin = hoop_base_margin
        self.self_margin = self_margin
        self._build_arm(data)
        self._build_obstacles(data)
        self._setup_analytic_ring(analytic_ring)
        self._setup_pairs(data, restricted)

    def _build_arm(self, data: dict) -> None:
        """Builds the arm's box hierarchy: leaves, then per part its groups and its root.

        Also the part of every box, and the self pairs (no joint neighbours, nor
        SELF_EXCLUDED).
        """
        arm = self.arm = _Tree()
        self._links = sorted({part["link"] for part in data["arm"]})
        leaves_of = {}
        for part in data["arm"]:
            idx = ARM_ORDER.index(part["part"])
            leaves_of[part["part"]] = [arm.add(b["T"], b["half"], self._links.index(part["link"]),
                                               b["name"], idx) for b in part["boxes"]]
        self._arm_leaves = np.arange(len(arm.name))
        roots = []
        for part in data["arm"]:
            leaves = leaves_of[part["part"]]
            if part["part"] == "hoop":
                names = [arm.name[k] for k in leaves]
                handle = [k for k, nm in zip(leaves, names) if nm.startswith("hoop_handle")]
                ring = [k for k, nm in zip(leaves, names) if nm.startswith("hoop_ring")]
                quarters = [arm.group(ring[q * len(ring) // 4:(q + 1) * len(ring) // 4],
                                      f"hoop_ring_quarter_{q}") for q in range(4)]
                roots.append(arm.group([arm.group(handle, "hoop_handle")] + quarters, "hoop"))
            else:
                roots.append(arm.group(leaves, part["part"]))
        arm.freeze()
        self._arm_roots = np.array(roots)
        part_of = np.array(arm.tag)
        self._arm_part = part_of
        self._arm_is_hoop = part_of == ARM_ORDER.index("hoop")
        self._table_boxes = self._arm_leaves[part_of[self._arm_leaves]
                                             != ARM_ORDER.index("base_link")]
        ri, rj = np.triu_indices(len(roots), 1)
        pr = part_of[self._arm_roots]
        keep = np.abs(pr[ri] - pr[rj]) > 1  # no joint neighbours
        keep &= np.array([frozenset((ARM_ORDER[a], ARM_ORDER[b])) not in SELF_EXCLUDED
                          for a, b in zip(pr[ri], pr[rj])])
        self._self_roots = (self._arm_roots[ri[keep]], self._arm_roots[rj[keep]])

    def _build_obstacles(self, data: dict) -> None:
        """Builds the obstacles' box hierarchy: cell, base, puzzle (with its bend as a group)."""
        obs = self.obs = _Tree()
        self._groups = ("cell", "base", "puzzle")
        roots = [obs.add(b["T"], b["half"], 0, b["name"], "cell") for b in data["cell"]]
        roots += [obs.add(b["T"], b["half"], 1, b["name"], "base") for b in data["base"]]
        puzzle = [obs.add(b["T"], b["half"], 2, b["name"], "puzzle") for b in data["puzzle"]]
        self._obs_leaves = np.arange(len(obs.name))
        bend = [k for k in puzzle if obs.name[k].startswith("puzzle_bend")]
        # The foot (HOOP_BASE_OBSTACLES) is a root of its own: a group's margin is that
        # of its leaves, so the foot (base margin) must not share one with the bar.
        own = [k for k in puzzle if obs.name[k] in HOOP_BASE_OBSTACLES]
        rest = [k for k in puzzle if k not in bend and k not in own]
        roots.append(obs.group(rest + [obs.group(bend, "puzzle_bend")], "puzzle"))
        roots += own
        obs.freeze()
        self._obs_roots = np.array(roots)
        self._obs_is_base = (np.array(obs.tag) == "base") | np.isin(
            np.array(obs.name), HOOP_BASE_OBSTACLES)
        self._obs_is_puzzle = (np.array(obs.tag) == "puzzle") & ~self._obs_is_base

    def _setup_analytic_ring(self, analytic_ring: bool) -> None:
        """Marks which boxes are the ring and the bar (for the closed-form ring check)."""
        obs = self.obs
        # analytic_ring: the ring against the bar (the wire's square bar) computed in closed
        # form per centreline point (point - circle), not with the ring's and the bar's
        # boxes; the handle, the foot and the base stay boxes (see ring_bar_distance).
        self.analytic_ring = analytic_ring
        arm_names = [str(x) for x in self.arm.name]
        self._arm_is_ring_node = np.array([nm.startswith("hoop_ring") for nm in arm_names])
        obs_names = [str(x) for x in obs.name]
        self._obs_is_bar_node = np.array([nm.startswith("puzzle") and nm not in
                                          ("puzzle", "puzzle_foot") for nm in obs_names])
        if analytic_ring:
            self._bar_local = bar_centreline()
            self._ring_link, self._ring_X = _ring_frame_in_link(self)

    def _setup_pairs(self, data: dict, restricted: bool) -> None:
        """Sets up the turntable and the box pairs to check.

        Arm x obstacles, arm x turntable, the arm against itself (restricted: only
        the pairs that can touch).
        """
        obs = self.obs
        self._turntable = data["turntable"]
        self._T_top_inv = np.linalg.inv(_fixed_frames()["T_top"])
        self._theta: float | None = None
        ia, ib = np.meshgrid(self._arm_roots, self._obs_roots, indexing="ij")
        self._env_roots = (ia.ravel(), ib.ravel())
        self._tt_roots = self._arm_roots
        self.restricted = restricted
        if restricted:  # only the pairs that can touch (PLANNER_EXPERIMENTS.md 9.11)
            near = np.array([self._arm_part[r] in RESTRICTED_NEAR_TASK for r in self._arm_roots])
            task = np.array([obs.tag[r] != "cell" for r in self._obs_roots])
            ia, ib = np.meshgrid(self._arm_roots[near], self._obs_roots[task], indexing="ij")
            self._env_roots = (ia.ravel(), ib.ravel())
            self._tt_roots = self._arm_roots[near]
            part_of_root = {ARM_ORDER[self._arm_part[r]]: r for r in self._arm_roots}
            pairs = [(part_of_root[a], part_of_root[b]) for a, b in RESTRICTED_SELF
                     if a in part_of_root and b in part_of_root]
            self._self_roots = (np.array([a for a, _ in pairs], dtype=int),
                                np.array([b for _, b in pairs], dtype=int))

    # --- posing ---

    def _pose_obstacles(self, theta: float) -> None:
        """Poses the obstacle boxes at turntable angle theta (cached for the last angle)."""
        if self._theta == theta:
            return
        frames = np.array([np.eye(4), self.model.base_T(theta), self.model.puzzle_T(theta)])
        M = frames[self.obs.frame] @ self.obs.local
        self._obs_boxes = Boxes(M[:, :3, 3], M[:, :3, :3], self.obs.half)
        tt = self.model.top_T(theta) @ self._T_top_inv
        self._tt_boxes = Boxes.of(self._turntable, tt)
        self._theta = theta

    def arm_boxes(self, q: np.ndarray) -> Boxes:
        """Poses all arm nodes (leaves first) in configuration q [rad]."""
        frames = link_frames(np.asarray(q, dtype=float))
        F = np.array([frames[link] for link in self._links])
        M = F[self.arm.frame] @ self.arm.local
        return Boxes(M[:, :3, 3], M[:, :3, :3], self.arm.half)

    def obstacle_boxes(self, theta: float) -> Boxes:
        """Poses all obstacle nodes (leaves first) with the turntable at theta [rad]."""
        self._pose_obstacles(theta)
        return self._obs_boxes

    SWEPT_SIDES = 4  # boxes per swept cylinder, rotated by 90 / SWEPT_SIDES deg (a 16-gon)

    def _swept_boxes(self) -> tuple[Boxes, np.ndarray, list[str]]:
        """Boxes enclosing the volume the task sweeps in a full turn (cached).

        Every task box (turntable, base, puzzle) sweeps a cylinder about the
        turntable axis: radius = its farthest corner, height = its own. Each
        cylinder lies in the intersection of SWEPT_SIDES boxes rotated against
        each other. Returns the boxes (SWEPT_SIDES per cylinder, consecutive),
        which cylinders are the puzzle's, and the cylinders' names.
        """
        if getattr(self, "_swept", None) is not None:
            return self._swept
        self._pose_obstacles(0.0)
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        task = np.flatnonzero(np.array(self.obs.tag) != "cell")
        task = task[task < len(self._obs_leaves)]  # the leaf boxes only
        sources = [(self._obs_boxes, k, str(self.obs.name[k]), self.obs.tag[k] == "puzzle")
                   for k in task]
        sources += [(self._tt_boxes, k, "turntable", False) for k in range(len(self._tt_boxes))]
        axis = np.asarray(self.model.axis_xy, float)
        c, R, h, is_puzzle, names = [], [], [], [], []
        for boxes, k, name, puzzle in sources:
            corners = boxes.c[k] + (signs * boxes.h[k]) @ boxes.R[k].T
            radius = float(np.linalg.norm(corners[:, :2] - axis, axis=1).max())
            z0, z1 = corners[:, 2].min(), corners[:, 2].max()
            for side in range(self.SWEPT_SIDES):
                a = side * (np.pi / 2) / self.SWEPT_SIDES
                c.append([axis[0], axis[1], (z0 + z1) / 2])
                R.append([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
                h.append([radius, radius, (z1 - z0) / 2])
            is_puzzle.append(puzzle)
            names.append(f"{name} (swept)")
        self._swept = (Boxes(np.array(c), np.array(R), np.array(h)), np.array(is_puzzle), names)
        return self._swept

    def swept_clearance(self, q: np.ndarray, hoop_puzzle_margin: float | None = None
                        ) -> tuple[float, tuple[str, str]]:
        """Least distance of the arm to the volume the task sweeps in a full turn.

        For a pose the robot holds while the turntable turns (waiting for the
        puzzle to come round). Margins as in clearance(); a lower bound.

        Args:
            q: Configuration [rad].
            hoop_puzzle_margin: The hoop's margin against the swept puzzle instead of
                the scene's (moves.WAIT_MARGIN for a waiting pose).

        Returns:
            Distance [m] (<= 0: too close) and the pair (arm box, swept body).
        """
        arm = self.arm_boxes(q)
        swept, is_puzzle, names = self._swept_boxes()
        leaves = self._arm_leaves
        k = self.SWEPT_SIDES
        n_cyl = len(names)
        ia = np.repeat(leaves, n_cyl * k)
        ib = np.tile(np.arange(n_cyl * k), len(leaves))
        gaps = box_gaps(arm, swept, ia, ib).reshape(len(leaves), n_cyl, k).max(axis=2)
        hp = self.hoop_puzzle_margin if hoop_puzzle_margin is None else hoop_puzzle_margin
        margin = np.where(self._arm_is_hoop[leaves][:, None] & is_puzzle[None, :],
                          hp, self.margin)
        gaps = gaps - margin
        a, b = np.unravel_index(int(np.argmin(gaps)), gaps.shape)
        return float(gaps[a, b]), (str(self.arm.name[leaves[a]]), names[b])

    def task_reach(self, theta: float) -> float:
        """Measures the largest distance of the turntable, base and puzzle boxes from its axis.

        With the turntable at omega, no task point moves faster than omega times this.

        Args:
            theta: Turntable angle [rad].

        Returns:
            The distance [m].
        """
        self._pose_obstacles(theta)
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        reach = 0.0
        task = np.flatnonzero(np.array(self.obs.tag) != "cell")
        for b, idx in ((self._obs_boxes, task),
                       (self._tt_boxes, np.arange(len(self._tt_boxes)))):
            corners = b.c[idx, None] + np.einsum("nij,nkj->nki", b.R[idx],
                                                 signs[None] * b.h[idx, None])
            reach = max(reach, float(np.linalg.norm(corners[..., :2] - self.model.axis_xy,
                                                    axis=2).max()))
        return reach

    def ring_bar_distance(self, q: np.ndarray, theta: float) -> float:
        """Bounds the distance between the hoop's ring and the puzzle's bar from below (no margin).

        The ring as a torus (centre circle RING_R, tube RING_TUBE), the bar as a round
        bar of radius BAR_RADIUS around its centreline, sampled every BAR_STEP. Per
        sample the distance to the ring's centre circle is closed form
        (sqrt((rho - R)^2 + z^2)); it is 1-Lipschitz along the centreline, so the true
        minimum is at least the sampled one minus BAR_STEP / 2. Only with
        analytic_ring.

        Args:
            q: Configuration [rad].
            theta: Turntable angle [rad].

        Returns:
            The lower bound [m].
        """
        W = link_frames(np.asarray(q, float))[self._ring_link] @ self._ring_X
        n = W[:3, 2]
        c = W[:3, 3] + RING_CENTRE_Z * n
        P = self.model.puzzle_T(theta)
        pts = self._bar_local @ P[:3, :3].T + P[:3, 3]
        d = pts - c
        z = d @ n
        rho = np.linalg.norm(d - np.outer(z, n), axis=1)
        to_circle = np.sqrt((rho - RING_R) ** 2 + z * z)
        return float(to_circle.min() - BAR_STEP / 2 - BAR_RADIUS - RING_TUBE)

    def part_lever_arms(self, q: np.ndarray) -> np.ndarray:
        """Computes per ARM_ORDER part and joint the lever arm (as lever_arms, per part).

        A joint change dq moves no point of part p further than sum_k r[p, k] |dq_k|
        (r is 0 for joints that do not move the part).

        Args:
            q: Configuration [rad].

        Returns:
            r (parts, 6): the largest distance of the part's boxes from the joint's
            axis point [m].
        """
        q = np.asarray(q, dtype=float)
        frames = link_frames(q)
        leaves = self._arm_leaves
        M = np.array([frames[link] for link in self._links])[self.arm.frame[leaves]] \
            @ self.arm.local[leaves]
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        local = signs[None] * self.arm.half[leaves][:, None]
        corners = M[:, None, :3, 3] + np.einsum("nij,nkj->nki", M[:, :3, :3], local)
        part = self._arm_part[leaves]
        r = np.zeros((len(ARM_ORDER), 6))
        for p in np.unique(part):
            pts = corners[part == p].reshape(-1, 3)
            for k in range(1, min(p, 6) + 1):  # joint k moves link k and everything after it
                r[p, k - 1] = np.linalg.norm(pts - frames[f"link{k}"][:3, 3], axis=1).max()
        return r

    def lever_arms(self, q: np.ndarray) -> np.ndarray:
        """Computes per joint the largest distance of any box it moves from its axis point.

        A joint change dq_k moves no point of the arm further than r_k |dq_k|, so
        sum_k r_k |dq_k| bounds the motion of every arm point (for small changes;
        callers keep a slack). Uses the distance to the axis POINT, which is at
        least the distance to the axis line.

        Args:
            q: Configuration [rad].

        Returns:
            r (6,) [m].
        """
        q = np.asarray(q, dtype=float)
        frames = link_frames(q)
        leaves = self._arm_leaves
        M = np.array([frames[link] for link in self._links])[self.arm.frame[leaves]] \
            @ self.arm.local[leaves]
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        local = signs[None] * self.arm.half[leaves][:, None]  # (n, 8, 3)
        corners = M[:, None, :3, 3] + np.einsum("nij,nkj->nki", M[:, :3, :3], local)
        part = self._arm_part[leaves]
        r = np.zeros(6)
        for k in range(1, 7):  # joint k moves link k and everything after it
            moved = corners[part >= k].reshape(-1, 3)
            r[k - 1] = np.linalg.norm(moved - frames[f"link{k}"][:3, 3], axis=1).max()
        return r

    # --- hierarchical search ---

    @staticmethod
    def _descend(A: Boxes, ta: _Tree, B: Boxes, tb: _Tree, i: np.ndarray, j: np.ndarray,
                 margin, skip=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Computes the gaps (margin subtracted) of node pairs, refining those closer than REFINE.

        A pair is refined by splitting the larger internal node into its children.

        Args:
            A, B: The posed nodes of the two hierarchies.
            ta, tb: The hierarchies.
            i, j: The starting node pairs.
            margin: margin(i, j): the margin of each pair [m].
            skip: skip(i, j): pairs to leave out (the ring against the bar with
                analytic_ring), or None.

        Returns:
            The final gaps and their node pairs (leaves, or nodes left unrefined).
        """
        out_g, out_i, out_j = [np.zeros(0)], [np.zeros(0, int)], [np.zeros(0, int)]
        while len(i):
            if skip is not None:
                keep = ~skip(i, j)
                i, j = i[keep], j[keep]
                if not len(i):
                    break
            g = box_gaps(A, B, i, j) - margin(i, j)
            split = (g < REFINE) & (ta.internal[i] | tb.internal[j])
            out_g.append(g[~split]), out_i.append(i[~split]), out_j.append(j[~split])
            ni, nj = [], []
            for a, b in zip(i[split], j[split]):
                if ta.internal[a] and (not tb.internal[b] or ta.size[a] >= tb.size[b]):
                    ni += ta.children[a]
                    nj += [b] * len(ta.children[a])
                else:
                    ni += [a] * len(tb.children[b])
                    nj += tb.children[b]
            i, j = np.array(ni, dtype=int), np.array(nj, dtype=int)
        return np.concatenate(out_g), np.concatenate(out_i), np.concatenate(out_j)

    def _turntable_gaps(self, arm: Boxes) -> tuple[np.ndarray, np.ndarray]:
        """Computes the gaps of arm nodes to the turntable, refining those closer than REFINE.

        The turntable lies in the intersection of its boxes, so its distance is at
        least the larger of the gaps to them.

        Returns:
            The gaps [m] (margin subtracted) and their arm nodes.
        """
        out_g, out_i = [], []
        i = self._tt_roots
        k = len(self._tt_boxes)
        while len(i):
            ii = np.repeat(i, k)
            jj = np.tile(np.arange(k), len(i))
            g = box_gaps(arm, self._tt_boxes, ii, jj).reshape(-1, k).max(axis=1) - self.margin
            split = (g < REFINE) & self.arm.internal[i]
            out_g.append(g[~split]), out_i.append(i[~split])
            i = np.array([c for a in i[split] for c in self.arm.children[a]], dtype=int)
        return np.concatenate(out_g), np.concatenate(out_i)

    # --- queries ---

    def clearance(self, q: np.ndarray, theta: float) -> SoftClearance:
        """Measures the arm's clearances in configuration q with the turntable at theta.

        Args:
            q: Configuration [rad].
            theta: Turntable angle [rad].

        Returns:
            The clearances (lower bounds, margins subtracted; see SoftClearance).
        """
        arm = self.arm_boxes(q)
        self._pose_obstacles(theta)
        best, pair = np.inf, ("", "")
        tb = self._table_boxes
        table = lowest_z(Boxes(arm.c[tb], arm.R[tb], arm.h[tb])) - self.table_z - self.margin
        k = int(np.argmin(table))
        best, pair = float(table[k]), (self.arm.name[tb[k]], "table")
        part_gaps = np.full(len(ARM_ORDER), np.inf)
        np.minimum.at(part_gaps, self._arm_part[tb], table)

        def env_margin(i, j):
            """The margin of each (arm box, obstacle box) pair."""
            hoop = self._arm_is_hoop[i]
            return np.where(hoop & self._obs_is_puzzle[j], self.hoop_puzzle_margin,
                            np.where(hoop & self._obs_is_base[j], self.hoop_base_margin,
                                     self.margin))

        skip = None
        if self.analytic_ring:
            def skip(i, j):
                """Whether a pair is left to the closed-form ring check."""
                return self._arm_is_ring_node[i] & self._obs_is_bar_node[j]
        g, i, j = self._descend(arm, self.arm, self._obs_boxes, self.obs, *self._env_roots,
                                env_margin, skip)
        if len(g):
            k = int(np.argmin(g))
            if g[k] < best:
                best, pair = float(g[k]), (self.arm.name[i[k]], self.obs.name[j[k]])
            np.minimum.at(part_gaps, self._arm_part[i], g)
        if self.analytic_ring:
            d = self.ring_bar_distance(q, theta) - self.hoop_puzzle_margin
            if d < best:
                best, pair = float(d), ("hoop_ring", "puzzle_bar")
            hoop = ARM_ORDER.index("hoop")
            part_gaps[hoop] = min(part_gaps[hoop], d)
        g, i = self._turntable_gaps(arm)
        k = int(np.argmin(g))
        if g[k] < best:
            best, pair = float(g[k]), (self.arm.name[i[k]], "turntable")
        np.minimum.at(part_gaps, self._arm_part[i], g)
        g, i, j = self._descend(arm, self.arm, arm, self.arm, *self._self_roots,
                                lambda i, j: self.self_margin)
        k = int(np.argmin(g))
        return SoftClearance(best, (str(pair[0]), str(pair[1])), float(g[k]),
                             (str(self.arm.name[i[k]]), str(self.arm.name[j[k]])), part_gaps)

    def group_distances(self, q: np.ndarray, theta: float) -> dict[str, float]:
        """Measures distances by obstacle group over all leaf pairs, with NO margins.

        Args:
            q: Configuration [rad].
            theta: Turntable angle [rad].

        Returns:
            Lower bounds [m] by group: "table", "cell", "task", "self".
        """
        arm = self.arm_boxes(q)
        self._pose_obstacles(theta)
        tb = self._table_boxes
        table = float((lowest_z(Boxes(arm.c[tb], arm.R[tb], arm.h[tb])) - self.table_z).min())
        ia, ib = (x.ravel() for x in np.meshgrid(self._arm_leaves, self._obs_leaves, indexing="ij"))
        env = box_gaps(arm, self._obs_boxes, ia, ib)
        cell = np.array(self.obs.tag)[ib] == "cell"
        k = len(self._tt_boxes)
        tt = box_gaps(arm, self._tt_boxes, np.repeat(self._arm_leaves, k),
                      np.tile(np.arange(k), len(self._arm_leaves))).reshape(-1, k).max(axis=1)
        si, sj = np.triu_indices(len(self._arm_leaves), 1)
        part = self._arm_part
        keep = np.abs(part[si] - part[sj]) > 1
        keep &= np.array([frozenset((ARM_ORDER[a], ARM_ORDER[b])) not in SELF_EXCLUDED
                          for a, b in zip(part[si], part[sj])])
        selfg = box_gaps(arm, arm, si[keep], sj[keep])
        return {"table": table, "cell": float(env[cell].min()),
                "task": float(min(env[~cell].min(), tt.min())), "self": float(selfg.min())}
