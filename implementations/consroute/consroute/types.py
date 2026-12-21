"""Core data types shared across the ConsRoute reference implementation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

#: Tier ordering used throughout; cheapest/weakest -> most expensive/strongest.
#: The paper's three tiers: DLM (device) / ELM (edge) / CLM (cloud).
TIER_ORDER: tuple = ("device", "edge", "cloud")


@dataclass(frozen=True)
class Endpoint:
    """A candidate endpoint at one tier of the device/edge/cloud topology.

    Attributes
    ----------
    name:
        Stable identifier, e.g. ``"device-dlm-1b"``.
    tier:
        One of ``"device"`` / ``"edge"`` / ``"cloud"``.
    activated_params:
        Number of *activated* model parameters (the paper counts the activated
        subset for MoE models; e.g. 37B for its CLM).  It is the multiplicative
        cost factor, see :meth:`~consroute.objective.UtilityScorer.cost_ms`.  The
        paper's cost is *not* monetary: "total number of activated model
        parameters multiplied by the number of generated tokens".
    base_latency_ms:
        Fixed end-to-end latency component (ms).  The paper counts computation
        time *and* communication delays in latency; we model latency as
        ``base + per_token * n_tokens``.
    per_token_latency_ms:
        Per generated-token end-to-end latency component (ms).
    """

    name: str
    tier: str
    activated_params: float
    base_latency_ms: float
    per_token_latency_ms: float

    def __post_init__(self) -> None:
        if self.tier not in TIER_ORDER:
            raise ValueError(f"unknown tier {self.tier!r}; expected one of {TIER_ORDER}")


@dataclass
class Observation:
    """A single query to be routed — ConsRoute's decision unit is per-query.

    ``representation`` is the query representation ``h_T``: in the paper this is
    the ``[EOS]`` hidden state of a DLM prefill over ``query + fixed
    instruction + [EOS]``.  It is optional here because the offline environment
    may not provide a real DLM; the router then uses a fallback representer
    (see :mod:`consroute.encoder`) — a documented fidelity loss, never a
    fabricated hidden state.
    """

    query: str
    history: tuple = field(default_factory=tuple)
    representation: Optional[Sequence[float]] = None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class TierOutcome:
    """Ground-truth outcome of serving one query on one tier.

    Used to fit the thresholds offline: ``correctness`` is Acc's per-query term
    (exact-match / LLM-judge in the paper), ``latency_ms`` is the end-to-end
    latency and ``n_tokens`` the number of generated tokens (the cost
    multiplier).
    """

    correctness: float
    latency_ms: float
    n_tokens: int
    activated_params: float


@dataclass(frozen=True)
class TrainingSample:
    """One offline-labeled sample used to fit ``f_theta`` and ``(tau1, tau2)``.

    ``consistency`` is the supervised label ``y``: in the paper the similarity
    between the DLM and a higher-tier response (Qwen3-Reranker-4B similarity,
    plus an enhanced signal — rule-based with a reference answer, a
    DeepSeek-V3 judge otherwise).  Offline we inject this value instead of a
    real reranker/judge.
    """

    representation: tuple
    consistency: float
    outcomes: Mapping[str, TierOutcome]

    def __post_init__(self) -> None:
        if not (0.0 <= self.consistency <= 1.0):
            raise ValueError("consistency label must lie in [0, 1]")


@dataclass(frozen=True)
class RouteDecision:
    """Result of routing one observation."""

    endpoint: Endpoint
    tier: str
    consistency: float
    cluster: int
    thresholds: tuple
    reason: str = ""