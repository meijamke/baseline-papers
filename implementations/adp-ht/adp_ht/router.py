"""ADP-HT router: online, budget-constrained model selection.

Wires the four pieces together (hybrid reward learner, K-bit tail-cost
estimator, dual-speed shadow price, retry gate) into a per-task policy:

* ``select`` scores every candidate endpoint with
  ``score(a) = UCB solve-probability(a) - shadow_price * cost_fraction(a)``
  (where ``cost_fraction`` is the pre-call cost bound divided by the budget)
  and returns the argmax (or a stop/refusal when nothing is affordable or
  worth spending on).
* ``observe`` ingests the actual outcome of a call and updates the ledger,
  reward learner, tail grid and shadow price.
* ``should_retry`` / the retry gate decide whether a failed task keeps
  consuming budget (and with which endpoint).
* ``run_episode`` drives a full seeded, offline simulation end-to-end via an
  injected outcome function (no network, no real model).

The pathwise ledger (Eq. 2) accumulates every charged call; when the remaining
budget can no longer cover the cheapest endpoint the router stops serving.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Optional

import numpy as np

from .retry import RetryGate
from .reward import HybridRewardModel
from .shadow_price import ShadowPrice
from .tail_cost import TailCostEstimator
from .types import Endpoint, HistoryEntry, Observation, RouteDecision


class ADPHTRouter:
    def __init__(self, budget, k_bits: int = 4, tail_quantile: float = 0.9,
                 ucb_c: float = 1.0, lambda_max: float = 5.0,
                 eta_fast: float = 0.3, eta_slow: float = 0.1,
                 horizon: Optional[int] = None, max_retries: int = 2,
                 min_gain: float = 0.0, l2: float = 1e-3, lr: float = 0.1,
                 reward_max_iter: int = 300, seed: int = 0):
        if budget <= 0:
            raise ValueError("budget must be > 0")
        self.budget = float(budget)
        self.remaining_budget = float(budget)
        self.ledger = 0.0
        self.seed = seed
        self.reward = HybridRewardModel(ucb_c=ucb_c, l2=l2, lr=lr,
                                        max_iter=reward_max_iter)
        self.tail = TailCostEstimator(k_bits=k_bits, tail_quantile=tail_quantile)
        self.shadow = ShadowPrice(budget=self.budget, horizon=horizon,
                                  lambda_max=lambda_max, eta_fast=eta_fast,
                                  eta_slow=eta_slow)
        self.gate = RetryGate(max_retries=max_retries, min_gain=min_gain)
        self.rng = np.random.default_rng(seed)
        self.solved_tasks: set = set()
        self.stopped = False
        self.attempts: dict[str, int] = {}
        self.trace: list = []  # (task_id, endpoint_id, output_tokens, solved)

    # -- offline fitting ---------------------------------------------------
    def fit(self, history: Iterable[HistoryEntry]) -> "ADPHTRouter":
        entries = list(history)
        self.reward.fit(entries)
        by_endpoint: dict[str, list] = {}
        for e in entries:
            by_endpoint.setdefault(e.endpoint_id, []).append(e.output_tokens)
        for eid, lengths in by_endpoint.items():
            self.tail.fit(eid, lengths)
        return self

    # -- scoring -----------------------------------------------------------
    def _score(self, features, endpoint: Endpoint, input_tokens: float):
        p = self.reward.ucb_score(features, endpoint.id)
        cb = self.tail.cost_bound(endpoint, input_tokens)
        # cost is a fraction of the budget so the score stays dimensionless and
        # comparable with the solve probability p in [0, 1]
        value = p - self.shadow.value * (cb / self.budget)
        return value, p, cb

    # -- selection ---------------------------------------------------------
    def select(self, observation: Observation, endpoints) -> RouteDecision:
        feats = np.asarray(observation.features, dtype=float).reshape(-1)
        in_tok = float(observation.input_tokens)
        if not endpoints:
            return RouteDecision(None, stop=True, reject=False, score=0.0,
                                 solve_prob=0.0, cost_bound=0.0,
                                 shadow_price=self.shadow.value, ranking=())
        scored = []
        for e in endpoints:
            value, p, cb = self._score(feats, e, in_tok)
            scored.append((e.id, value, p, cb))
        scored.sort(key=lambda t: t[1], reverse=True)
        ranking = tuple((eid, val) for eid, val, _, _ in scored)
        best_id, best_val, best_p, best_cb = scored[0]
        min_cost = min(cb for _, _, _, cb in scored)
        shadow = self.shadow.value
        if self.stopped or self.remaining_budget < min_cost:
            return RouteDecision(None, stop=True, reject=False, score=best_val,
                                 solve_prob=best_p, cost_bound=best_cb,
                                 shadow_price=shadow, ranking=ranking)
        if best_val <= 0.0:
            return RouteDecision(None, stop=False, reject=True, score=best_val,
                                 solve_prob=best_p, cost_bound=best_cb,
                                 shadow_price=shadow, ranking=ranking)
        return RouteDecision(best_id, stop=False, reject=False, score=best_val,
                             solve_prob=best_p, cost_bound=best_cb,
                             shadow_price=shadow, ranking=ranking)

    # -- outcome ingestion -------------------------------------------------
    def observe(self, observation: Observation, endpoint: Endpoint,
                output_tokens: float, solved: bool) -> None:
        feats = np.asarray(observation.features, dtype=float).reshape(-1)
        cost = endpoint.cost(observation.input_tokens, output_tokens)
        self.ledger += cost
        self.remaining_budget = self.budget - self.ledger
        self.reward.update(endpoint.id, feats, bool(solved))
        self.tail.update(endpoint.id, output_tokens)
        self.shadow.update(cost / self.budget, self.remaining_budget / self.budget)
        self.trace.append((observation.task_id, endpoint.id, float(output_tokens), bool(solved)))
        if solved:
            self.solved_tasks.add(observation.task_id)
        if self.remaining_budget < 0:
            self.stopped = True

    # -- retry -------------------------------------------------------------
    def should_retry(self, observation: Observation, endpoints) -> Optional[str]:
        """Best affordable endpoint to retry with, or ``None``."""
        retries_used = max(self.attempts.get(observation.task_id, 0) - 1, 0)
        feats = np.asarray(observation.features, dtype=float).reshape(-1)
        in_tok = float(observation.input_tokens)
        best_id = None
        best_val = -math.inf
        best_p = 0.0
        best_cb = 0.0
        for e in endpoints:
            value, p, cb = self._score(feats, e, in_tok)
            if value > best_val:
                best_val, best_p, best_cb, best_id = value, p, cb, e.id
        if best_id is None:
            return None
        if self.gate.decide(retries_used, self.remaining_budget / self.budget,
                            best_p, best_cb / self.budget, self.shadow.value):
            return best_id
        return None

    # -- end-to-end offline simulation -------------------------------------
    def run_episode(self, observations, endpoints,
                    outcome_fn: Callable[[Endpoint, Observation], tuple]) -> dict:
        """Serve a stream of tasks offline.

        ``outcome_fn(endpoint, observation) -> (output_tokens, solved)`` is the
        injected outcome model (synthetic or a recorded trace).  Returns a dict
        of summary stats.  Deterministic given the seed and inputs.
        """
        by_id = {e.id: e for e in endpoints}
        calls = 0
        retries = 0
        rejects = 0
        for obs in observations:
            if self.stopped:
                break
            decision = self.select(obs, endpoints)
            if decision.stop:
                self.stopped = True
                break
            if decision.reject:
                rejects += 1
                continue
            ep = by_id[decision.endpoint_id]
            attempts = 0
            while True:
                out_tok, ok = outcome_fn(ep, obs)
                ok = bool(ok)
                self.observe(obs, ep, out_tok, ok)
                attempts += 1
                calls += 1
                self.attempts[obs.task_id] = attempts
                if ok:
                    break
                if self.stopped:
                    break
                retry_id = self.should_retry(obs, endpoints)
                if retry_id is None:
                    break
                retries += 1
                ep = by_id[retry_id]
        return {
            "calls": calls,
            "retries": retries,
            "rejects": rejects,
            "solved": len(self.solved_tasks),
            "ledger": self.ledger,
            "remaining_budget": self.remaining_budget,
            "stopped": self.stopped,
        }