"""Routing topologies and their path-state enumeration.

A *state* is the ordered tuple of endpoints visited so far (a path).  Escalating
("continue") always appends exactly one endpoint and the graph is acyclic and
never revisits an endpoint, so a child state is strictly longer than its parent
and decreasing path length is a valid reverse-topological order for the backward
Bellman DP.

The two reported settings from the paper are ``T3_3B_14B_70B_GPT`` (fixed chain)
and ``T5_full_skip_DAG`` (skip-connected DAG); the registry below mirrors the
official one.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

from .cost import COST
from .types import Topology

TOPOLOGIES: Dict[str, "Topology"] = {
    "T1_3B_14B_GPT": Topology(
        "T1_3B_14B_GPT", "3B",
        {"3B": ("14B",), "14B": ("GPT",), "GPT": ()}),
    "T3_3B_14B_70B_GPT": Topology(
        "T3_3B_14B_70B_GPT", "3B",
        {"3B": ("14B",), "14B": ("70B",), "70B": ("GPT",), "GPT": ()}),
    "T4_3B_choose_14B_or_70B_GPT": Topology(
        "T4_3B_choose_14B_or_70B_GPT", "3B",
        {"3B": ("14B", "70B"), "14B": ("GPT",), "70B": ("GPT",), "GPT": ()}),
    "T5_full_skip_DAG": Topology(
        "T5_full_skip_DAG", "3B",
        {"3B": ("14B", "70B", "GPT"), "14B": ("70B", "GPT"),
         "70B": ("GPT",), "GPT": ()}),
    "T7_14B_70B_GPT": Topology(
        "T7_14B_70B_GPT", "14B",
        {"14B": ("70B",), "70B": ("GPT",), "GPT": ()}),
}

FIXED_CHAIN = "T3_3B_14B_70B_GPT"
SKIP_DAG = "T5_full_skip_DAG"


def model_successors(topo: Topology, model: str) -> Tuple[str, ...]:
    return topo.successors.get(model, ())


def reachable_states(topo: Topology) -> List[Tuple[str, ...]]:
    """All reachable path states, longest first (reverse-topological order)."""
    seen: set = set()
    stack: List[Tuple[str, ...]] = [(topo.start,)]
    while stack:
        s = stack.pop()
        if s in seen:
            continue
        seen.add(s)
        for j in model_successors(topo, s[-1]):
            stack.append(s + (j,))
    return sorted(seen, key=lambda s: (-len(s), s))


def state_successors(topo: Topology, state: Tuple[str, ...]) -> List[Tuple[str, ...]]:
    """Child states reachable by one escalation from ``state``."""
    return [state + (j,) for j in model_successors(topo, state[-1])]


def nodes_of(topo: Topology) -> List[str]:
    return sorted({m for s in reachable_states(topo) for m in s})


def escalation_costs(topo: Topology) -> List[float]:
    start = topo.start
    return sorted({COST[m] for m in nodes_of(topo) if m != start})


def succ_by_cost(topo: Topology, state: Tuple[str, ...]) -> List[Tuple[str, ...]]:
    """Child states ordered by successor-model cost ascending (tie-break order)."""
    return sorted(state_successors(topo, state), key=lambda cs: COST[cs[-1]])


def make_chain_topology(endpoints: Iterable[str], name: str = "chain") -> Topology:
    """Build a fixed-chain topology from an ordered list of endpoint ids."""
    ids = list(endpoints)
    succ = {m: (ids[i + 1],) if i + 1 < len(ids) else () for i, m in enumerate(ids)}
    return Topology(name, ids[0], succ)