"""Dual-speed shadow price on the pathwise budget constraint (reconstruction).

The paper keeps a shadow price (a Lagrange multiplier on the budget constraint,
Eq. 2) that raises the effective price of expensive endpoints as the remaining
budget shrinks, and updates it on *two* timescales:

* **fast** — reacts to the most recent charge versus its own running average
  (overspend now -> immediately more expensive).
* **slow** — a *pacing multiplier* comparing the fraction of budget consumed to
  the fraction of the schedule elapsed (ahead of pace -> steadily more
  expensive).

All quantities are **dimensionless fractions of the initial budget**, so the
value ``lambda`` is O(1) and multiplies a per-call cost expressed as a fraction
of budget in the selection score ``solve_prob - lambda * cost_fraction``.  The
combined value is clipped to ``[0, lambda_max]``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


class ShadowPrice:
    def __init__(self, budget: float, horizon: Optional[int] = None,
                 lambda_max: float = 5.0, eta_fast: float = 0.3,
                 eta_slow: float = 0.1):
        if budget <= 0:
            raise ValueError("budget must be > 0")
        self.budget = float(budget)
        self.horizon = horizon
        self.lambda_max = float(lambda_max)
        self.eta_fast = float(eta_fast)
        self.eta_slow = float(eta_slow)
        self._fast = 0.0
        self._slow = 0.0
        self._avg_frac = 0.0
        self._n = 0

    @property
    def value(self) -> float:
        return float(np.clip(self._fast + self._slow, 0.0, self.lambda_max))

    @property
    def fast(self) -> float:
        return float(self._fast)

    @property
    def slow(self) -> float:
        return float(self._slow)

    def update(self, charged_frac: float, remaining_frac: float) -> None:
        """``charged_frac`` / ``remaining_frac`` are fractions of the budget."""
        c = float(charged_frac)
        rem = float(remaining_frac)
        self._n += 1

        # fast timescale: instantaneous deviation from the running mean charge
        self._avg_frac += (c - self._avg_frac) / self._n
        self._fast += self.eta_fast * (c - self._avg_frac)

        # slow timescale: pacing vs. the budget-consumption schedule
        used = float(np.clip(1.0 - rem, 0.0, 1.0))
        scheduled = self._scheduled_fraction(rem)
        self._slow += self.eta_slow * (used - scheduled)

        self._fast = float(np.clip(self._fast, -self.lambda_max, self.lambda_max))
        self._slow = float(np.clip(self._slow, 0.0, self.lambda_max))

    def _scheduled_fraction(self, remaining_frac: float) -> float:
        if self.horizon and self.horizon > 0:
            return float(np.clip(self._n / self.horizon, 0.0, 1.0))
        # no horizon: estimate the total number of tasks as the tasks served so
        # far plus the tasks the remaining budget can still cover at the running
        # average charge; the scheduled fraction is n / total_estimated.
        if self._avg_frac > 0.0:
            total_est = self._n + max(remaining_frac, 0.0) / self._avg_frac
            if total_est > 0.0:
                return float(np.clip(self._n / total_est, 0.0, 1.0))
        return 0.0