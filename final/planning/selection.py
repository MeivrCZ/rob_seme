"""The least-joint-travel selection of one configuration per checkpoint (dynamic programming).

Phase 2 (planning), used by the planner for a stopped turntable
(planning.static_planner). Every IK solution within the joint limits is a candidate; the sequence with the least
total joint travel (sum of ||q_k - q_(k-1)||), i.e. the closest configurations, is
chosen. Candidates that collide at their checkpoint and transitions whose move collides
can be ruled out, and the selection runs again.
"""

from __future__ import annotations

import numpy as np


class Selector:
    """Least-total-joint-travel sequence (DP), with candidates and transitions ruled out.

    The step costs ||q_k - q_(k-1)|| are computed once; ruling something out
    only masks them, so selecting again is cheap.

    Attributes:
        cands: Per checkpoint k its candidate configurations (M_k, 6) [rad], float32.
        start: Cost of each candidate of checkpoint 0 (its joint distance from
            q_first, or zeros without one) (M_0,) [rad].
        steps: Per transition k - 1 -> k the joint distances (M_k, M_(k-1)) [rad];
            a forbidden transition is set to inf.
        ok: Per checkpoint, which candidates are still allowed (M_k,) bool.
    """

    def __init__(self, cands: list[np.ndarray], q_first: np.ndarray | None = None) -> None:
        """Precomputes the step costs between consecutive checkpoints' candidates.

        Args:
            cands: Per checkpoint the candidate configurations (M_k, 6) [rad].
            q_first: Fixed configuration before checkpoint 0 [rad], or None
                (checkpoint 0 is free).
        """
        self.cands = [np.asarray(c, dtype=np.float32) for c in cands]
        self.start = (np.zeros(len(cands[0]), np.float32) if q_first is None
                      else np.linalg.norm(self.cands[0] - np.float32(q_first), axis=1))
        self.steps = [np.linalg.norm(cur[:, None, :] - prev[None, :, :], axis=2)
                      for prev, cur in zip(self.cands, self.cands[1:])]  # (M_k, M_k-1)
        self.ok = [np.ones(len(c), bool) for c in cands]

    def ban(self, k: int, i: int) -> None:
        """Rules out candidate i of checkpoint k (e.g. it collides there).

        Args:
            k: Checkpoint index.
            i: Candidate index at checkpoint k.
        """
        self.ok[k][i] = False

    def forbid(self, k: int, a: int, b: int) -> None:
        """Rules out the move from candidate a of checkpoint k - 1 to candidate b of k.

        Args:
            k: Checkpoint the move ends at (>= 1).
            a: Candidate index at checkpoint k - 1.
            b: Candidate index at checkpoint k.
        """
        self.steps[k - 1][b, a] = np.inf

    def select(self) -> list[int] | None:
        """Returns the sequence with the least total joint travel.

        Returns:
            The chosen candidate index per checkpoint, or None if the ruled-out
            candidates and transitions leave no sequence.
        """
        cost = np.where(self.ok[0], self.start, np.inf)
        back = []
        for k, step in enumerate(self.steps, start=1):
            total = step + cost[None, :]
            back.append(np.argmin(total, axis=1))
            cost = np.where(self.ok[k], total[np.arange(len(step)), back[-1]], np.inf)
        if not np.isfinite(cost).any():
            return None
        chosen = [int(np.argmin(cost))]
        for b in reversed(back):
            chosen.append(int(b[chosen[-1]]))
        return chosen[::-1]


def select_closest(cands: list[np.ndarray], q_first: np.ndarray | None = None,
                   forbidden: set[tuple[int, int, int]] = frozenset()) -> list[int] | None:
    """Candidate per checkpoint with the least total joint travel (see Selector).

    Args:
        cands: Per checkpoint the candidate configurations (M_k, 6).
        q_first: Fixed configuration of checkpoint 0's predecessor, or None
            (checkpoint 0 is free: the robot is brought there beforehand).
        forbidden: Transitions ruled out, as (k, index at k - 1, index at k).

    Returns:
        The chosen index per checkpoint, or None if a checkpoint has none or
        the forbidden transitions leave no sequence.
    """
    if any(len(c) == 0 for c in cands):
        return None
    selector = Selector(cands, q_first)
    for k, a, b in forbidden:
        selector.forbid(k, a, b)
    return selector.select()
