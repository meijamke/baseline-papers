"""PACE: Perceived-Latency-Aware Cascading Service Routing and Filler Control
(arXiv 2609.10372) — pure-Python, offline reference implementation.

A per-request router that selects one of three cascade levels (L0 semantic
cache / L1 retrieval direct return / L2 pure LLM) via a load-adaptive
threshold cascade, and jointly decides whether to launch a small filler model
with a latency-aware waiting budget.

The routing logic (Eq. (1)-(10)) is an exact transcription of the paper's
deployable heuristic and contains no learned parameters; the only places a
live system is required — the query encoder / retriever, the online load
signals and the filler model — are injectable interfaces with deterministic
offline fallbacks.  See README.md for the fidelity boundary.
"""

from .cache import (
    CacheEntry,
    LexicalVolatilityClassifier,
    SemanticCache,
    VolatilityClassifier,
)
from .data import (
    default_endpoints,
    make_poisson_arrivals,
    make_synthetic_request,
    make_synthetic_requests,
    make_ttft_samples,
)
from .filler import ConstantFiller, Filler, FillerController, FillerParams
from .latency import (
    clip,
    constraints_satisfied,
    coverage,
    expected_pl,
    path_latency,
    perceived_latency,
    ptfr,
)
from .load import LoadMonitor, affine_normalize
from .router import PaceRouter
from .scores import HashingScoreProvider, ScoreProvider
from .thresholds import (
    SteadyStateGate,
    ThresholdController,
    ThresholdParams,
    adaptive_thresholds,
)
from .types import Endpoint, Level, RequestSignal, RoutingDecision, Thresholds

__all__ = [
    "Endpoint",
    "Level",
    "RequestSignal",
    "RoutingDecision",
    "Thresholds",
    "LoadMonitor",
    "affine_normalize",
    "ThresholdParams",
    "adaptive_thresholds",
    "SteadyStateGate",
    "ThresholdController",
    "Filler",
    "ConstantFiller",
    "FillerParams",
    "FillerController",
    "ScoreProvider",
    "HashingScoreProvider",
    "VolatilityClassifier",
    "LexicalVolatilityClassifier",
    "SemanticCache",
    "CacheEntry",
    "PaceRouter",
    "clip",
    "path_latency",
    "ptfr",
    "perceived_latency",
    "coverage",
    "expected_pl",
    "constraints_satisfied",
    "default_endpoints",
    "make_synthetic_request",
    "make_synthetic_requests",
    "make_poisson_arrivals",
    "make_ttft_samples",
]

__version__ = "0.1.0"