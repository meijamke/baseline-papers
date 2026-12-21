"""Core data types for the PACE reference implementation (arXiv 2609.10372).

PACE routes each dialogue request through a three-level cascade — L0 semantic
cache / L1 retrieval direct return / L2 pure-LLM generation — and jointly
decides whether a small "filler" model should occupy the waiting window.

These objects carry the *routing decision* and the inputs that feed the
deployable heuristic policy (Eq. (1)-(11)); they do not carry any real model
output (embedding, retrieved text or LLM tokens), which is the offline
fidelity boundary documented in the README.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Level(str, Enum):
    """The three cascade levels (service levels) of the paper."""

    CACHE = "cache"          # L0 semantic cache (t_path ~= 0)
    RETRIEVAL = "retrieval"  # L1 retrieval direct return (t_path in [0.2, 0.5] s)
    LLM = "llm"              # L2 pure LLM (t_path = TTFT in [1, 4] s)


@dataclass(frozen=True)
class Endpoint:
    """A candidate service endpoint, mapped to one of the three levels.

    ``latency_s`` is the *representative* path latency ``t_path`` for the
    level: ~0 for L0, a value in [0.2, 0.5] s for L1.  For L2 the value is
    ignored because the paper sets ``t_path = TTFT`` (the online EWMA
    estimate), so it is overwritten at decision time.
    """

    name: str
    level: Level
    latency_s: float = 0.0
    cost_tokens: float = 0.0  # per-request token cost (constraint term in Eq. (4))


@dataclass(frozen=True)
class RequestSignal:
    """Per-request observation fed to the router.

    ``cache_score`` is the similarity between the query embedding and the best
    semantic-cache entry; ``retrieval_score`` is the top retrieval relevance.
    Both are in [0, 1].  ``elapsed_s`` is ``t_emb + t_route``, i.e. the time
    already spent on embedding and routing before the path starts.
    """

    query: str
    cache_score: float
    retrieval_score: float
    elapsed_s: float = 0.0


@dataclass(frozen=True)
class Thresholds:
    """The two cascade thresholds at decision time, plus the gate mode."""

    cache: float
    direct: float
    mode: str  # "adaptive" or "static"


@dataclass(frozen=True)
class RoutingDecision:
    """One routing decision: the chosen level/endpoint plus the filler policy.

    ``filler_launched`` is the speculative launch flag ``s`` (Eq. (9)), decided
    *before* the path is known.  ``filler_shown`` is the effective outcome:
    a launched filler survives only when the path is L2 (an instant path
    cancels it, Section III-B).  ``perceived_latency_s`` uses ``filler_shown``.
    """

    level: Level
    endpoint: str | None
    filler_launched: bool
    filler_shown: bool
    waiting_budget_s: float
    ptfr_s: float
    perceived_latency_s: float
    load_index: float
    inst_prob: float
    thresholds: Thresholds
