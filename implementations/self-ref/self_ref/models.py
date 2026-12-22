"""Core data structures for the Self-REF (arXiv 2410.13284) router.

The paper routes each query from a *local* model (Llama3-8B-Instruct class, one
the user can fine-tune) to a larger *cloud* model (Llama3-70B-Instruct class,
API-access) when the local confidence token signals low confidence; it also
supports *abstaining* (rejecting the local answer) outright.  These dataclasses
model the two-endpoint cascade plus the abstain outcome.
"""
from __future__ import annotations

from dataclasses import dataclass

LOCAL_TIER = "local"
CLOUD_TIER = "cloud"

ACTION_LOCAL = "local"
ACTION_CLOUD = "cloud"
ACTION_ABSTAIN = "abstain"


@dataclass(frozen=True)
class Endpoint:
    """A candidate model endpoint in the local/cloud cascade.

    ``cost_per_token`` and ``seconds_per_step`` are optional *bench-side*
    accounting values used only for reporting.  They are **not** part of the
    paper's decision rule: the paper's cost is "GPU hours + latency" (§6) and
    there is no numeric price model, so these fields merely let downstream
    benches fill in real numbers.
    """

    name: str
    tier: str
    cost_per_token: float = 0.0
    seconds_per_step: float = 0.0


@dataclass(frozen=True)
class Observation:
    """The routing observation: the query plus the local model's answer ``ŷ``.

    The paper's confidence token labels the *self-generated* answer: the base
    model answers first, and correctness is judged on that answer (not on the
    ground-truth answer itself).  ``answer`` is that self-generated ŷ; the
    confidence provider turns ``(query, answer)`` into token probabilities.
    """

    query: str
    answer: str


@dataclass(frozen=True)
class RouteDecision:
    """The outcome of routing one observation."""

    action: str
    confidence: float
    route_threshold: float
    abstain_threshold: float
    endpoint: Endpoint | None

    @property
    def is_local(self) -> bool:
        return self.action == ACTION_LOCAL

    @property
    def is_cloud(self) -> bool:
        return self.action == ACTION_CLOUD

    @property
    def is_abstain(self) -> bool:
        return self.action == ACTION_ABSTAIN