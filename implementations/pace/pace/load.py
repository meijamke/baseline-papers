"""Load-adaptive signals (arXiv 2609.10372, Section III-C).

- Eq. (5): EWMA of the observed TTFT,
  ``TTFT_hat_n = TTFT_hat_{n-1} + alpha (TTFT_n - TTFT_hat_{n-1})``,
  ``alpha = 0.3``, cold-start prior ``1.5`` s.
- Arrival rate ``r(t)`` = count in a 60 s sliding window / 60.
- Normalization to [0, 1] by clipped affine maps anchored at ``[1, 4]`` s for
  TTFT and ``[0, 8]`` req/s for the rate.
- Eq. (6): ``lambda = clip(0.7 z(TTFT_hat) + 0.3 z(r))`` in [0, 1].

The monitor is a plain stateful object: callers inject observed TTFT samples
(after L2 completions) and arrival timestamps, so no live backend is required.
"""

from __future__ import annotations


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def affine_normalize(x: float, lo: float, hi: float) -> float:
    """Clipped affine map of ``x`` into [0, 1], anchored at ``[lo, hi]``."""
    if hi <= lo:
        return 0.0
    return _clip((x - lo) / (hi - lo), 0.0, 1.0)


class LoadMonitor:
    """Maintains the two online signals and the load index ``lambda`` (Eq. (6))."""

    def __init__(
        self,
        *,
        alpha: float = 0.3,
        ttft_init: float = 1.5,
        window_s: float = 60.0,
        ttft_anchor: tuple[float, float] = (1.0, 4.0),
        rate_anchor: tuple[float, float] = (0.0, 8.0),
        w_ttft: float = 0.7,
        w_rate: float = 0.3,
    ) -> None:
        self.alpha = alpha
        self.ttft_hat = ttft_init
        self.window_s = window_s
        self.ttft_anchor = ttft_anchor
        self.rate_anchor = rate_anchor
        self.w_ttft = w_ttft
        self.w_rate = w_rate
        self._arrivals: list[float] = []
        self._last_now: float = 0.0

    @property
    def last_now(self) -> float:
        """Timestamp of the most recent observed arrival (0.0 before any)."""
        return self._last_now

    def observe_ttft(self, ttft: float) -> float:
        """Eq. (5): update and return the EWMA after an L2 completion."""
        self.ttft_hat += self.alpha * (ttft - self.ttft_hat)
        return self.ttft_hat

    def observe_arrival(self, now: float) -> float:
        """Record a request arrival and return the current rate (req/s)."""
        self._arrivals.append(now)
        self._last_now = now
        cutoff = now - self.window_s
        self._arrivals = [t for t in self._arrivals if t >= cutoff]
        return self.rate(now)

    def rate(self, now: float | None = None) -> float:
        """Arrival rate ``r(t)`` = sliding-window count / window length."""
        t = self._last_now if now is None else now
        cutoff = t - self.window_s
        count = sum(1 for a in self._arrivals if a >= cutoff)
        return count / self.window_s

    def load_index(self, now: float | None = None) -> float:
        """Eq. (6): combined load index ``lambda`` in [0, 1]."""
        z_ttft = affine_normalize(self.ttft_hat, *self.ttft_anchor)
        z_rate = affine_normalize(self.rate(now), *self.rate_anchor)
        return _clip(self.w_ttft * z_ttft + self.w_rate * z_rate, 0.0, 1.0)
