"""Load-adaptive threshold modulation and steady-state gating (Section III-C).

- Eq. (7)/(8): ``theta = theta_hi - lambda (theta_hi - theta_lo)``, with the
  paper's bounds
  ``theta_cache in [0.90, 0.98]`` and ``theta_direct in [0.70, 0.85]``.
- Steady-state gating ("adaptive kill switch"): run adaptively while the
  regime changes, otherwise pin both thresholds at the deployed static point
  ``0.95 / 0.75``.  Triggers are evaluated on 60 s-window statistics:
    1. rate-regime change  ``r_w / r_{w-1} not in [2/3, 1.5]``
    2. load fluctuation   ``F_w > 0.25``   (trailing-window rate coefficient of variation)
    3. latency-pressure change  ``|lambda_w - lambda_{w-1}| > 0.05``
  with a hold period of ``H = 10`` windows after the last trigger.  Cold start
  is ``adaptive``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from statistics import mean, pstdev

from .types import Thresholds


@dataclass(frozen=True)
class ThresholdParams:
    """Deployed bounds and the static operating point (Section III-C)."""

    cache_lo: float = 0.90
    cache_hi: float = 0.98
    direct_lo: float = 0.70
    direct_hi: float = 0.85
    static_cache: float = 0.95
    static_direct: float = 0.75


def adaptive_thresholds(lam: float, params: ThresholdParams) -> tuple[float, float]:
    """Eq. (7) and (8): both thresholds follow one affine law in ``lambda``."""
    cache = params.cache_hi - lam * (params.cache_hi - params.cache_lo)
    direct = params.direct_hi - lam * (params.direct_hi - params.direct_lo)
    return cache, direct


class _Window:
    """One fixed-length aggregation window of the gate."""
    __slots__ = ("idx", "arrivals", "lambdas", "window_s")

    def __init__(self, idx: int, window_s: float) -> None:
        self.idx = idx
        self.window_s = window_s
        self.arrivals: list[float] = []
        self.lambdas: list[float] = []

    def cv_rate(self, rate_bin_s: float) -> float:
        """Coefficient of variation of the trailing-window arrival *rate* (``F_w``).

        The window is split into ``rate_bin_s``-second bins; each bin's arrival
        rate is its count divided by the bin's length, and ``F_w`` is the
        population std of those per-bin rates over their mean.  Under a constant
        arrival rate the per-bin rates coincide (``F_w == 0``); a within-window
        rate change spreads the bins apart (``F_w`` grows).  The paper's
        ``trailing-window rate CV`` (§IV-F) refers to this rate dispersion, not
        the inter-arrival-gap CV.
        """
        if len(self.arrivals) < 2:
            return 0.0
        start = self.idx * self.window_s
        n_bins = max(1, ceil(self.window_s / rate_bin_s))
        counts = [0] * n_bins
        for t in self.arrivals:
            k = int((t - start) // rate_bin_s)
            if k < 0:
                k = 0
            elif k >= n_bins:
                k = n_bins - 1
            counts[k] += 1
        rates = []
        for k in range(n_bins):
            lo = k * rate_bin_s
            hi = min((k + 1) * rate_bin_s, self.window_s)
            if hi > lo:
                rates.append(counts[k] / (hi - lo))
        m = mean(rates)
        if m <= 0:
            return 0.0
        return pstdev(rates) / m

    @property
    def rate(self) -> float:
        """"Window arrival count / nominal window length (req/s)."""
        return len(self.arrivals) / self.window_s

    @property
    def mean_lambda(self) -> float:
        return mean(self.lambdas) if self.lambdas else 0.0


class SteadyStateGate:
    """Track windows and pick ``adaptive`` vs ``static`` mode.

    A window is finalized lazily when the first request of the *next* window
    arrives, so the mode lags by at most one window — the paper's
    "detection-plus-hold" lag.
    """

    def __init__(
        self,
        *,
        window_s: float = 60.0,
        hold: int = 10,
        rate_ratio: tuple[float, float] = (2.0 / 3.0, 1.5),
        cv_threshold: float = 0.25,
        rate_bin_s: float = 10.0,
        lambda_delta: float = 0.05,
    ) -> None:
        self.window_s = window_s
        self.hold = hold
        self.rate_ratio = rate_ratio
        self.cv_threshold = cv_threshold
        self.rate_bin_s = rate_bin_s
        self.lambda_delta = lambda_delta
        self.mode = "adaptive"          # cold start
        self.hold_remaining = hold
        self._cur: _Window | None = None
        self._prev: _Window | None = None

    def observe(self, now: float, lam: float) -> str:
        """Record one request's (timestamp, load index) and return the mode."""
        idx = int(now // self.window_s)
        if self._cur is None or self._cur.idx != idx:
            self._finalize(self._cur)
            self._cur = _Window(idx, self.window_s)
        self._cur.arrivals.append(now)
        self._cur.lambdas.append(lam)
        return self.mode

    def _finalize(self, w: _Window | None) -> None:
        if w is None:
            return
        triggered = self._triggered(self._prev, w) if self._prev is not None else False
        if triggered:
            self.mode = "adaptive"
            self.hold_remaining = self.hold
        else:
            self.hold_remaining -= 1
            if self.hold_remaining <= 0:
                self.hold_remaining = 0
                self.mode = "static"
        self._prev = w

    def _triggered(self, prev: _Window, cur: _Window) -> bool:
        lo, hi = self.rate_ratio
        if prev.rate > 0 and not (lo <= cur.rate / prev.rate <= hi):
            return True
        if cur.cv_rate(self.rate_bin_s) > self.cv_threshold:
            return True
        if abs(cur.mean_lambda - prev.mean_lambda) > self.lambda_delta:
            return True
        return False


class ThresholdController:
    """Combines the affine law (Eq. (7)/(8)) with the steady-state gate."""

    def __init__(self, params: ThresholdParams | None = None, gate: SteadyStateGate | None = None) -> None:
        self.params = params or ThresholdParams()
        self.gate = gate or SteadyStateGate()

    def current(self, now: float, lam: float) -> Thresholds:
        self.gate.observe(now, lam)
        if self.gate.mode == "static":
            return Thresholds(self.params.static_cache, self.params.static_direct, "static")
        cache, direct = adaptive_thresholds(lam, self.params)
        return Thresholds(cache, direct, "adaptive")