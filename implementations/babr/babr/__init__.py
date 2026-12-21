"""BABR: Boundary-Adaptive Bellman Routing.

Reference implementation of arXiv 2612.02027 as a pure-Python (NumPy-only),
offline, seeded policy.  See ``README.md`` for usage and the fidelity boundary.
"""

from .types import (
    Endpoint,
    Frame,
    Query,
    RouteDecision,
    Step,
    Topology,
    TopoPolicy,
)
from .cost import (
    COST,
    R_A10_USD_PER_HOUR,
    cloud_call_gpu_seconds,
    cloud_call_usd,
    gpu_seconds_to_usd,
    human_deferral_cost,
    usd_to_gpu_seconds,
)
from .topology import (
    TOPOLOGIES,
    escalation_costs,
    make_chain_topology,
    nodes_of,
    reachable_states,
    state_successors,
)
from .certify import (
    beta_ppf,
    betai,
    counts,
    cp_certificate,
    cp_lower,
    cp_upper,
    tune_delta_split,
)
from .rules import admits, opt_stats, select
from .bellman import simulate, train_dp
from .router import BABRRouter, make_split, subsplit_fit
from .synthetic import (
    frame_from_queries,
    make_calibration,
    make_endpoints,
    make_queries,
    make_topology,
)

__all__ = [
    "BABRRouter",
    "Endpoint",
    "Frame",
    "Query",
    "RouteDecision",
    "Step",
    "Topology",
    "TopoPolicy",
    "COST",
    "R_A10_USD_PER_HOUR",
    "cloud_call_gpu_seconds",
    "cloud_call_usd",
    "gpu_seconds_to_usd",
    "human_deferral_cost",
    "usd_to_gpu_seconds",
    "TOPOLOGIES",
    "escalation_costs",
    "make_chain_topology",
    "nodes_of",
    "reachable_states",
    "state_successors",
    "beta_ppf",
    "betai",
    "counts",
    "cp_certificate",
    "cp_lower",
    "cp_upper",
    "tune_delta_split",
    "admits",
    "opt_stats",
    "select",
    "simulate",
    "train_dp",
    "make_split",
    "subsplit_fit",
    "frame_from_queries",
    "make_calibration",
    "make_endpoints",
    "make_queries",
    "make_topology",
]
