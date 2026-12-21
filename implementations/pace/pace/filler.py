"""Joint path-filler controller (arXiv 2609.10372, Section III-D).

The filler controller decides, *speculatively and before the routing outcome
is known*:

- Eq. (9): whether to launch the small filler model,
  ``s = 1[ P(inst) <= 0.7 ]``, where ``P(inst)`` is the fraction of instant
  paths (L0 or L1) among the last ``N = 32`` routing decisions, with a cold
  start prior of ``0.3``.
- Eq. (10): the latency-aware waiting budget
  ``B = clip(beta * TTFT_hat - t_elapsed, B_min, B_max)`` with ``beta = 0.8``,
  ``B_min = 0.2`` s, ``B_max = 1.2`` s.

An instant path cancels a launched filler (Section III-B), so the *effective*
filler only appears on an L2 path.
"""

from __future__ import annotations

from dataclasses import dataclass


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class Filler:
    """The small filler model (injected; the real model is offline-unavailable).

    ``first_frame_time`` returns how many seconds pass until the filler's
    first frame is visible, or ``None`` if it fails (PACE then emits a short
    canned placeholder instantly).
    """

    def first_frame_time(self, budget_s: float) -> float | None:
        raise NotImplementedError


class ConstantFiller(Filler):
    """A filler whose first frame always appears after a fixed delay.

    The default ``0.4`` s is the paper's worked example ("a filler emitted at
    0.4 s against a 2 s informative delay").
    """

    def __init__(self, t_f: float = 0.4) -> None:
        self.t_f = t_f

    def first_frame_time(self, budget_s: float) -> float | None:
        return self.t_f


@dataclass(frozen=True)
class FillerParams:
    inst_prior: float = 0.3
    window_n: int = 32
    inst_threshold: float = 0.7
    beta: float = 0.8
    budget_min: float = 0.2
    budget_max: float = 1.2


class FillerController:
    def __init__(self, params: FillerParams | None = None, model: Filler | None = None) -> None:
        self.params = params or FillerParams()
        self.model = model or ConstantFiller()
        self._history: list[float] = []

    @property
    def inst_prob(self) -> float:
        """``P(inst)`` over the last ``N`` routing decisions (prior when empty)."""
        recent = self._history[-self.params.window_n :]
        if not recent:
            return self.params.inst_prior
        return sum(recent) / len(recent)

    def launch(self) -> bool:
        """Eq. (9): the speculative launch flag ``s``."""
        return self.inst_prob <= self.params.inst_threshold

    def budget(self, ttft_hat: float, elapsed_s: float) -> float:
        """Eq. (10): latency-aware waiting budget ``B`` (seconds)."""
        raw = self.params.beta * ttft_hat - elapsed_s
        return _clip(raw, self.params.budget_min, self.params.budget_max)

    def record_path(self, instant: bool) -> None:
        """Append this request's path outcome to the ``P(inst)`` window."""
        self._history.append(1.0 if instant else 0.0)
        if len(self._history) > self.params.window_n:
            self._history = self._history[-self.params.window_n :]
