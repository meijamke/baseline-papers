"""Retry gate: decides whether a failed task keeps consuming budget (Eq. 2's G).

After a failed call the router may spend more budget to retry the same task with
another (or the same) endpoint.  The gate approves a retry iff:

1. the task has not exhausted ``max_retries`` retries, and
2. the remaining budget still covers the pre-call cost bound of the candidate, and
3. the shadow-priced expected value of the retry is positive:
   ``solve_prob - shadow_price * cost_fraction > min_gain``.

``remaining_budget`` and ``cost_bound`` are both passed as *fractions of the
initial budget*, keeping every quantity dimensionless.  This is the mechanism
the notes call "retry gate 决定失败任务是否继续占预算".
"""

from __future__ import annotations


class RetryGate:
    def __init__(self, max_retries: int = 2, min_gain: float = 0.0):
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.max_retries = int(max_retries)
        self.min_gain = float(min_gain)

    def decide(self, retries_used: int, remaining_frac: float,
               solve_prob: float, cost_frac: float, shadow_price: float) -> bool:
        if retries_used >= self.max_retries:
            return False
        if remaining_frac < float(cost_frac):
            return False
        value = float(solve_prob) - float(shadow_price) * float(cost_frac) - self.min_gain
        return value > 0.0