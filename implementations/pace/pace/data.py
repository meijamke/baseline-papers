"""Synthetic inputs for the offline reference (seeded, deterministic).

The router's threshold/filler logic is exact and parameter-free; the only
place randomness appears is the *input* signals (query scores) and any load
trace.  All randomness here goes through a local ``random.Random(seed)``, so
the same seed reproduces the same scores and therefore the same routing
decision (README, "reproducibility").
"""

from __future__ import annotations

import random

from .types import Endpoint, Level, RequestSignal


def default_endpoints() -> tuple[Endpoint, ...]:
    """One candidate endpoint per cascade level (the paper's edge/cloud split).

    ``latency_s`` is the representative ``t_path`` for L0 (~0) and L1
    (0.35 s, inside the paper's [0.2, 0.5] s range); L2's value is ignored
    because the router uses the online TTFT-hat.  ``cost_tokens`` is a
    *placeholder* per-request token cost for the Eq. (4) cost constraint;
    the real dollar figure is mapped by the benchmark's pricing.
    """

    return (
        Endpoint("edge-cache", Level.CACHE, latency_s=0.0, cost_tokens=0.0),
        Endpoint("edge-retrieval", Level.RETRIEVAL, latency_s=0.35, cost_tokens=60.0),
        Endpoint("cloud-llm", Level.LLM, latency_s=0.0, cost_tokens=900.0),
    )


def make_synthetic_request(
    rng: random.Random,
    *,
    query: str | None = None,
    cache_score: float | None = None,
    retrieval_score: float | None = None,
    elapsed_s: float = 0.05,
) -> RequestSignal:
    """One seeded request; unspecified scores are drawn from ``rng`` in [0, 1)."""
    q = query if query is not None else f"question about item {rng.randint(0, 10**6)}"
    cs = cache_score if cache_score is not None else rng.random()
    rs = retrieval_score if retrieval_score is not None else rng.random()
    return RequestSignal(q, cs, rs, elapsed_s)


def make_synthetic_requests(n: int, *, seed: int = 0) -> list[RequestSignal]:
    """``n`` seeded requests for demos/tests."""
    rng = random.Random(seed)
    return [make_synthetic_request(rng) for _ in range(n)]


def make_poisson_arrivals(n: int, *, rate: float, seed: int = 0, start: float = 0.0) -> list[float]:
    """Deterministic Poisson-ish arrival timestamps at ``rate`` req/s.

    Uses inverse-CDF sampling on a local RNG; equivalent real traces could be
    replayed instead.
    """

    rng = random.Random(seed)
    times: list[float] = []
    t = start
    for _ in range(n):
        t += rng.expovariate(rate)
        times.append(t)
    return times


def make_ttft_samples(n: int, *, low: float = 1.0, high: float = 4.0, seed: int = 0) -> list[float]:
    """Uniform TTFT samples in ``[low, high]`` s for driving the EWMA (Eq. (5))."""
    rng = random.Random(seed)
    return [rng.uniform(low, high) for _ in range(n)]