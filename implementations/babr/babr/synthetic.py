"""Synthetic, seeded data generators for offline fitting, certification and the
public "observation + endpoints" interface.

The generated signal model is a calibrated-risk cascade: each endpoint model has
a base accuracy that degrades with query difficulty, and its *self-assessed*
confidence is a noisy estimate of its true chance of being correct.  The
commit-risk predictors therefore have something real to learn, and the pairwise
agreement columns (two models both already run) carry continuation signal.
Everything is deterministic given the seed.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .cost import COST, DEFAULT_MODELS
from .features import all_feature_columns, all_pairs, label_columns
from .topology import make_chain_topology, SKIP_DAG, TOPOLOGIES
from .types import Endpoint, Frame, Query, Topology

# base exact-match accuracy per default cascade model (synthetic, illustrative)
ACCURACY = {"3B": 0.55, "14B": 0.68, "70B": 0.82, "GPT": 0.95}
DIFF_SLOPE = 0.5        # how much query difficulty shifts P(wrong)
CONF_NOISE = 0.6        # logit noise in the model's self-assessed confidence
AGREE_RIGHT = 0.9       # P(agree | both correct)
AGREE_WRONG = 0.3       # P(agree | not both correct)
EPS = 1e-9


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def make_endpoints(models: Sequence[str] = DEFAULT_MODELS) -> List[Endpoint]:
    """The default candidate endpoint list (local A10 tiers + cloud), plus the
    human deferral endpoint whose cost is ``h`` (set separately by the router)."""
    eps = []
    for i, m in enumerate(models):
        kind = "cloud" if m == "GPT" else "local"
        eps.append(Endpoint(id=m, kind=kind, cost=COST[m]))
    eps.append(Endpoint(id="human", kind="human", cost=0.0))  # h is injected at fit time
    return eps


def make_topology(skip_dag: bool = False, name: str | None = None) -> Topology:
    """The default fixed chain (or skip-connected DAG) topology."""
    return TOPOLOGIES[SKIP_DAG if skip_dag else "T3_3B_14B_70B_GPT"]


def _generate(n: int, seed: int, models: Sequence[str]) -> Dict[str, np.ndarray]:
    models = list(models)
    rng = np.random.default_rng(seed)
    n = int(n)
    difficulty = rng.uniform(0.0, 1.0, n)
    qlen = np.clip(50.0 + 450.0 * difficulty + rng.normal(0.0, 10.0, n), 1.0, None)

    cols: Dict[str, np.ndarray] = {}
    cols["qkey"] = np.array([f"q{i:05d}" for i in range(n)], dtype=object)
    cols["qlen"] = qlen.astype(float)

    wrong: Dict[str, np.ndarray] = {}
    conf: Dict[str, np.ndarray] = {}
    for m in models:
        a = ACCURACY.get(m, 0.7)
        p_wrong = np.clip(1.0 - a + DIFF_SLOPE * (difficulty - 0.5), 0.001, 0.999)
        w = (rng.random(n) < p_wrong).astype(float)
        base_conf = 1.0 - p_wrong
        logit_c = np.log(base_conf / (1.0 - base_conf)) + rng.normal(0.0, CONF_NOISE, n)
        c = _sigmoid(logit_c)
        wrong[m] = w
        conf[m] = c
        cols[f"wrong_{m}"] = w
        cols[f"conf_{m}"] = c
        cols[f"u_{m}"] = 1.0 - c
        cols[f"entropy_{m}"] = -(c * np.log(c + EPS) + (1.0 - c) * np.log(1.0 - c + EPS))
        cols[f"margin_{m}"] = np.abs(c - 0.5) * 2.0

    for a, b in all_pairs(models):
        both_right = (1.0 - wrong[a]) * (1.0 - wrong[b])
        p_agree = AGREE_RIGHT * both_right + AGREE_WRONG * (1.0 - both_right)
        cols[f"agree_{a}_{b}"] = (rng.random(n) < p_agree).astype(float)

    return cols


def frame_from_queries(queries: Sequence[Query], models: Sequence[str]) -> Frame:
    """Build the columnar ``Frame`` a fit/evaluate call consumes, from ``Query``
    observations.  Missing features default to 0; missing labels default to 0
    (inference rows have no ground truth)."""
    models = list(models)
    queries = list(queries)
    cols: Dict[str, np.ndarray] = {}
    cols["qkey"] = np.array([q.query_id for q in queries], dtype=object)
    for fn in all_feature_columns(models):
        cols[fn] = np.array([q.features.get(fn, 0.0) for q in queries], dtype=float)
    for m in models:
        lab = [q.labels[f"wrong_{m}"] if (q.labels and f"wrong_{m}" in q.labels) else 0.0
               for q in queries]
        cols[f"wrong_{m}"] = np.array(lab, dtype=float)
    return Frame(cols)


def make_calibration(n: int, seed: int, models: Sequence[str] = DEFAULT_MODELS) -> Frame:
    """Offline calibration rows (features + ground-truth wrongness labels)."""
    return Frame(_generate(n, seed, list(models)))


def make_queries(n: int, seed: int, models: Sequence[str] = DEFAULT_MODELS) -> List[Query]:
    """Inference observations (features only; no labels)."""
    cols = _generate(n, seed, list(models))
    models = list(models)
    feats = all_feature_columns(models)
    queries = []
    for i in range(n):
        queries.append(Query(
            query_id=str(cols["qkey"][i]),
            features={fn: float(cols[fn][i]) for fn in feats},
            labels=None,
        ))
    return queries