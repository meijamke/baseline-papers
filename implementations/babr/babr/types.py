"""Shared data types and the tiny columnar store used by the BABR reference
implementation.

The router never talks to a real model or a billing API.  Callers inject
*observations* (a query plus its observable per-model confidence signals), a
*target topology* (the ordered chain of candidate endpoints plus the human
deferral sink), and — only in offline fitting/certification — ground-truth
wrongness labels.  Everything else is pure NumPy and deterministic given a seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class Endpoint:
    """A candidate model / endpoint in the routing cascade.

    ``kind`` is one of ``local`` / ``cloud`` / ``human``; ``cost`` is the
    per-call trajectory cost in *A10-equivalent GPU-second units* (see
    ``babr.cost``).  The human deferral endpoint carries the deferral price
    ``h`` in the same units.
    """

    id: str
    kind: str = "local"
    cost: float = 1.0


@dataclass(frozen=True)
class Topology:
    """A routing DAG over candidate endpoints.

    ``start`` is the entry endpoint id; ``successors`` maps each endpoint id to
    the endpoints it may escalate ("continue") into.  A fixed chain is the
    special case where every node has at most one successor; a skip-connected
    DAG allows jumps (e.g. local-3B → cloud directly).
    """

    name: str
    start: str
    successors: Dict[str, Tuple[str, ...]]


@dataclass(frozen=True)
class Query:
    """One observation: a task plus its injectable per-model signals.

    ``features`` maps signal names to scalars (confidence-family signals of the
    candidate endpoints, static metadata, pairwise agreements).  ``labels`` maps
    ``wrong_<model>`` to ``{0,1}`` ground truth and is used *only* for offline
    risk-predictor fitting and certification; at inference time it is ``None``.
    """

    query_id: str
    features: Dict[str, float]
    labels: Optional[Dict[str, float]] = None


@dataclass(frozen=True)
class Step:
    """One per-step decision: ``commit`` / ``continue`` / ``defer``."""

    action: str               # "commit" | "continue" | "defer"
    endpoint: str             # the model at this step; "human" when defer


@dataclass(frozen=True)
class RouteDecision:
    """The router's per-query output: the full step trajectory and the final
    selected endpoint (or the human deferral)."""

    query_id: str
    steps: Tuple[Step, ...]
    final_action: str                       # "commit_<m>" or "defer_<m>"
    selected_endpoint: str                  # "<m>" or "human"
    committed: bool
    trajectory_cost: float
    path: str                               # e.g. "3B->14B->commit"


class Frame:
    """A minimal columnar store (dict of column name -> 1-D ``np.ndarray``).

    This is the offline stand-in for the pandas DataFrame the official code
    uses; keeping it to a dict of arrays removes the pandas dependency.
    """

    __slots__ = ("_cols", "_n")

    def __init__(self, columns: Mapping[str, Sequence]):
        cols = {}
        for k, v in columns.items():
            cols[str(k)] = np.asarray(v)
        if not cols:
            raise ValueError("Frame needs at least one column")
        lengths = {len(v) for v in cols.values()}
        if len(lengths) != 1:
            raise ValueError(f"column length mismatch: {sorted(len(v) for v in cols.values())}")
        self._cols = cols
        self._n = lengths.pop()

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, key: str) -> np.ndarray:
        return self._cols[key]

    def __contains__(self, key: str) -> bool:
        return key in self._cols

    def get(self, key: str, default=None):
        return self._cols.get(key, default)

    def column_names(self):
        return tuple(self._cols.keys())

    def matrix(self, cols: Sequence[str]) -> np.ndarray:
        """Stack the listed columns into a float (n, k) matrix."""
        return np.column_stack([self._cols[c] for c in cols])

    def where(self, mask: np.ndarray) -> "Frame":
        return Frame({k: v[mask] for k, v in self._cols.items()})

    def with_column(self, name: str, values: Sequence) -> "Frame":
        cols = dict(self._cols)
        cols[name] = np.asarray(values)
        return Frame(cols)


@dataclass
class TopoPolicy:
    """A fitted BABR routing policy (threshold structure).

    ``mu`` / ``nu`` are the (scaled) dual multipliers for the selective-risk and
    automation-coverage constraints; ``alpha`` the risk target; ``h`` the
    deferral price; ``cont`` the continuation-value ridge regressors
    ``{(state, model): RidgeRegressor}``.
    """

    topo: Topology
    mu: float
    nu: float
    alpha: float
    h: float
    cont: Dict[Tuple[Tuple[str, ...], str], "object"] = field(default_factory=dict)