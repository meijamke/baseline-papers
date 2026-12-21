"""Latency quantities of PACE (arXiv 2609.10372, Section III-A).

- Eq. (1): PTFR(q) = t_emb + t_route + t_path, with t_path ~= 0 (L0),
  t_path in [0.2, 0.5] s (L1), t_path = TTFT in [1, 4] s (L2).
- Eq. (2): PL(q) = min(t_f, t_i) if a filler is shown, else t_i, where
  t_i = PTFR.
- Eq. (3): coverage cov(t_f, t_i) = t_f if t_f <= t_i (filler first),
  else t_i.
- Eq. (4): min_{pi,phi} E[PL(q)]  s.t.  E[Q(q)] >= Q0, E[C(q)] <= C0.

Everything here is a pure function of scalar inputs; the online signals that
would come from a live system (TTFT, t_f) are supplied by the caller, which is
what keeps the code offline and injectable.
"""

from __future__ import annotations

from .types import Level


def clip(x: float, lo: float, hi: float) -> float:
    """Clamp ``x`` into ``[lo, hi]`` (used by Eq. (6) and Eq. (10))."""
    return max(lo, min(hi, x))


def path_latency(level: Level, endpoint_latency_s: float, ttft_hat: float) -> float:
    """Return ``t_path`` for a level (Eq. (1)'s per-path term).

    L2 uses the online EWMA ``ttft_hat`` because the paper sets
    ``t_path = TTFT`` there; L1 uses the endpoint's configured retrieval
    latency; L0 is ~0.
    """
    if level is Level.CACHE:
        return 0.0
    if level is Level.RETRIEVAL:
        return endpoint_latency_s
    return ttft_hat


def ptfr(elapsed_s: float, t_path: float) -> float:
    """Eq. (1): perceived time to first informative response."""
    return elapsed_s + t_path


def perceived_latency(filler_shown: bool, t_f: float, t_i: float) -> float:
    """Eq. (2): user-perceived latency."""
    if filler_shown:
        return min(t_f, t_i)
    return t_i


def coverage(t_f: float, t_i: float) -> float:
    """Eq. (3): how much of the waiting window a filler covers."""
    return t_f if t_f <= t_i else t_i


def expected_pl(pl_values) -> float:
    """``E[PL]`` used by Eq. (4); plain mean over per-request PL samples."""
    if not pl_values:
        return 0.0
    return sum(pl_values) / len(pl_values)


def constraints_satisfied(mean_quality: float, mean_cost: float, q0: float, c0: float) -> bool:
    """Eq. (4)'s constraint pair: ``E[Q] >= Q0`` and ``E[C] <= C0``."""
    return mean_quality >= q0 and mean_cost <= c0
