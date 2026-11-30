"""The least-joint-travel selection of one configuration per checkpoint (dynamic programming).

Every IK solution within the joint limits is a candidate; the sequence with the least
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
    """

    def __init__(self, cands: list[np.ndarray], q_first: np.ndarray | None = None) -> None:
        """Precomputes the step costs between consecutive checkpoints' candidates."""
        self.cands = [np.asarray(c, dtype=np.float32) for c in cands]
        self.start = (np.zeros(len(cands[0]), np.float32) if q_first is None
                      else np.linalg.norm(self.cands[0] - np.float32(q_first), axis=1))
        self.steps = [np.linalg.norm(cur[:, None, :] - prev[None, :, :], axis=2)
                      for prev, cur in zip(self.cands, self.cands[1:])]  # (M_k, M_k-1)
        self.ok = [np.ones(len(c), bool) for c in cands]

    def ban(self, k: int, i: int) -> None:
        """Rules out candidate i of checkpoint k."""
        self.ok[k][i] = False

    def forbid(self, k: int, a: int, b: int) -> None:
        """Rules out the move from candidate a of checkpoint k - 1 to candidate b of k."""
        self.steps[k - 1][b, a] = np.inf

    def select(self) -> list[int] | None:
        """The best sequence of candidate indices, or None if none is left."""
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
