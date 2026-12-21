"""The ConsRoute router: fit offline, route per-query.

Pipeline (matching the paper):

1. encode each query to ``h_T`` (paper: DLM prefill ``[EOS]`` hidden state);
2. fit ``f_theta`` (MLP) to predict the consistency ``S_hat(x)``;
3. cluster the query representations with K-means (K by the elbow method, or
   explicit);
4. learn ``(tau1, tau2)`` per cluster (Bayesian optimisation / grid);
5. route a query to the cheapest tier expected to be consistent with a
   stronger model:  ``S_hat >= tau2 -> device``,
   ``tau1 <= S_hat < tau2 -> edge``, ``S_hat < tau1 -> cloud``.

The router is deterministic at inference time; fitting is reproducible for a
fixed ``seed``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .cluster import elbow_k, kmeans, nearest_centroid
from .encoder import HiddenStateRepresenter, QueryRepresenter, fit_normalizer
from .objective import UtilityScorer, cluster_objective, route_tier
from .predictor import ConsistencyPredictor, MLPConsistencyPredictor
from .thresholds import BayesianOptimizer
from .types import TIER_ORDER, Endpoint, Observation, RouteDecision, TrainingSample


@dataclass(frozen=True)
class _ClusterModel:
    centroid: tuple
    tau1: float
    tau2: float


class ConsRouteRouter:
    """Consistency-aware three-tier router (device / edge / cloud)."""

    def __init__(
        self,
        endpoints: Sequence[Endpoint],
        representer: Optional[QueryRepresenter] = None,
        predictor: Optional[ConsistencyPredictor] = None,
        optimizer=None,
        scorer: Optional[UtilityScorer] = None,
        n_clusters: Optional[int] = None,
        k_max: int = 5,
        seed: int = 0,
    ) -> None:
        by_tier = {e.tier: e for e in endpoints}
        if set(by_tier) != set(TIER_ORDER):
            raise ValueError("need exactly one endpoint per tier (device/edge/cloud)")
        self.endpoints = list(endpoints)
        self._by_tier = {e.tier: e for e in self.endpoints}
        self.seed = seed
        self.representer = representer
        self.predictor = predictor
        self.optimizer = optimizer if optimizer is not None else BayesianOptimizer()
        self.scorer = scorer
        self.n_clusters = n_clusters
        self.k_max = k_max
        self._clusters: List[_ClusterModel] = []
        self._fitted = False

    # ------------------------------------------------------------------ fit
    def fit(
        self, samples: Sequence[TrainingSample], reference_tokens: Optional[int] = None
    ) -> "ConsRouteRouter":
        if len(samples) == 0:
            raise ValueError("fit() needs at least one training sample")
        reps = [list(s.representation) for s in samples]
        dim = len(reps[0])
        if self.representer is None:
            # Paper-faithful default: read h_T straight off the observation.
            self.representer = HiddenStateRepresenter(dim)

        # 1/2. fit the consistency predictor f_theta (MLP)
        if self.predictor is None:
            self.predictor = MLPConsistencyPredictor(input_dim=dim, hidden_dim=16)
        if isinstance(self.predictor, MLPConsistencyPredictor):
            mean, std = fit_normalizer(reps)
            ys = [s.consistency for s in samples]
            self.predictor.fit(reps, ys, mean=mean, std=std, seed=self.seed)
        else:
            fitter = getattr(self.predictor, "fit", None)
            if callable(fitter) and not getattr(self.predictor, "_fitted", True):
                fitter(reps, [s.consistency for s in samples])
        scores = self.predictor.predict_many(reps)

        # 3. cluster the representations
        k = self.n_clusters if self.n_clusters is not None else elbow_k(reps, self.k_max, seed=self.seed)
        k = max(1, min(k, len(samples)))
        assignments, _inertia, centroids = kmeans(reps, k, seed=self.seed)

        # 4. per-cluster thresholds; scorer anchors need a reference token count
        if self.scorer is None:
            ref = reference_tokens if reference_tokens is not None else _mean_tokens(samples)
            self.scorer = UtilityScorer.from_endpoints(self.endpoints, ref)

        self._clusters = []
        for c in range(k):
            indices = [i for i, a in enumerate(assignments) if a == c]
            score_map = {i: scores[i] for i in indices}
            objective = cluster_objective(samples, score_map, self.scorer)
            tau1, tau2, _value = self.optimizer.optimize(objective, seed=self.seed)
            self._clusters.append(_ClusterModel(tuple(centroids[c]), tau1, tau2))
        self._fitted = True
        return self

    # ---------------------------------------------------------------- route
    def _assign(self, rep: Sequence[float]) -> Tuple[int, _ClusterModel]:
        idx = nearest_centroid(rep, [c.centroid for c in self._clusters])
        return idx, self._clusters[idx]

    def route(self, observation: Observation) -> RouteDecision:
        if not self._fitted:
            raise RuntimeError("route() called before fit()")
        rep = self.representer.encode(observation)
        score = self.predictor.predict(rep)
        cluster_idx, cluster = self._assign(rep)
        tier = route_tier(score, cluster.tau1, cluster.tau2)
        endpoint = self._by_tier[tier]
        return RouteDecision(
            endpoint=endpoint,
            tier=tier,
            consistency=score,
            cluster=cluster_idx,
            thresholds=(cluster.tau1, cluster.tau2),
            reason=f"score {score:.4f} vs tau=({cluster.tau1:.4f}, {cluster.tau2:.4f})",
        )

    def route_batch(self, observations: Sequence[Observation]) -> List[RouteDecision]:
        return [self.route(o) for o in observations]

    @property
    def thresholds(self) -> List[Tuple[float, float]]:
        """Per-cluster ``(tau1, tau2)``, for reproducibility checks."""
        return [(c.tau1, c.tau2) for c in self._clusters]


def _mean_tokens(samples: Sequence[TrainingSample]) -> int:
    total = 0
    for s in samples:
        total += next(iter(s.outcomes.values())).n_tokens
    return max(1, int(round(total / len(samples))))
