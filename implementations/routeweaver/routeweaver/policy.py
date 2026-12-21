"""The router policy interface and two offline implementations.

``RouterPolicy`` is the seam where the trained Qwen3-4B router (with hidden
states / token logprobs) would plug in for a real deployment.  Offline, two
stand-ins are provided:

* :class:`ReferenceRouterPolicy` — a deterministic, seed-free heuristic that
  reproduces the *decision structure* (mode + per-step worker + sub-query
  shape) so the pipeline runs with no model at all.
* :class:`ParametricPolicy` — small numpy linear heads over the synthetic
  features, whose weights are fitted by :mod:`routeweaver.comet_grpo`.  It
  exposes log-probabilities for the mode and worker choices so the offline
  fitter can exercise the PPO/clip/KL machinery.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from . import features
from .grammar import MODES
from .structure import assemble, choose_paradigm, plan_steps
from .types import Endpoint, Mode, Observation, RoutingDecision

EPS = 1e-12


def make_rng(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(seed)


class RouterPolicy(ABC):
    """Plug-in interface: observation + candidate endpoints -> decision."""

    @abstractmethod
    def route(
        self, obs: Observation, endpoints: tuple[Endpoint, ...], rng: np.random.Generator
    ) -> RoutingDecision:
        """Select mode and per-step workers for one observation."""


class ReferenceRouterPolicy(RouterPolicy):
    """Deterministic heuristic stand-in (not the trained router).

    Mode and worker choices come from keyword overlap between the question and
    the worker capability descriptions, plus a coarse clause count.  No random
    state is used, so a given observation always routes identically.
    """

    def route(
        self, obs: Observation, endpoints: tuple[Endpoint, ...], rng: np.random.Generator
    ) -> RoutingDecision:
        mode = self.select_mode(obs, endpoints)
        if mode is Mode.SINGLE:
            worker = (self.best_worker(obs.question, endpoints),)
        elif mode is Mode.MULTI:
            skeleton = plan_steps(mode, None, obs.question)
            worker = tuple(self.best_worker(sk.query, endpoints) for sk in skeleton)
        else:
            paradigm = choose_paradigm(obs.question)
            skeleton = plan_steps(mode, paradigm, obs.question)
            worker = tuple(self.best_worker(sk.query, endpoints) for sk in skeleton)
            return assemble(obs, mode, paradigm, worker)
        return assemble(obs, mode, None, worker)

    def select_mode(self, obs: Observation, endpoints: tuple[Endpoint, ...]) -> Mode:
        q = obs.question
        ql = q.lower()
        if any(k in ql for k in ("plan ", "compare", "why should", "prove", "derive", "critique")):
            return Mode.AGENTIC
        if q.count(";") + q.count("\n") >= 1:
            return Mode.MULTI
        return Mode.SINGLE

    @staticmethod
    def best_worker(query: str, endpoints: tuple[Endpoint, ...]) -> str:
        """Argmax keyword-overlap score, ties broken by lowest id."""
        qv = features._keyword_vector(query)
        scores = [
            float(np.dot(qv, features._keyword_vector(ep.capabilities))) for ep in endpoints
        ]
        best = max(range(len(endpoints)), key=lambda i: (scores[i], -i))
        return endpoints[best].id


class ParametricPolicy(RouterPolicy):
    """Small linear policy over synthetic features (offline, trainable).

    Two heads: a 3-way mode head and a shared per-endpoint worker head.  This
    abstracts the Qwen3-4B token autoregression to *action-level* categorical
    distributions (mode + per-step worker), which is the fidelity trade-off the
    offline fitter exercises.
    """

    def __init__(self, seed: int | None = None):
        rng = make_rng(seed)
        self.W_mode = rng.standard_normal((3, features.MODE_DIM)) * 0.1
        self.b_mode = rng.standard_normal(3) * 0.1
        self.w_worker = rng.standard_normal(features.WORKER_DIM) * 0.1

    # -- forward / log-probabilities -------------------------------------
    def mode_logits(self, obs: Observation, endpoints: tuple[Endpoint, ...]) -> np.ndarray:
        return self.W_mode @ features.mode_features(obs, endpoints) + self.b_mode

    def worker_logits(
        self, sub_query: str, history: tuple[str, ...], endpoints: tuple[Endpoint, ...]
    ) -> np.ndarray:
        obs = Observation(sub_query, history)
        return np.array(
            [float(self.w_worker @ features.worker_features(obs, ep)) for ep in endpoints]
        )

    @staticmethod
    def _log_softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max()
        log_z = np.log(np.exp(z).sum() + EPS)
        return z - log_z

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max()
        e = np.exp(z)
        return e / (e.sum() + EPS)

    def log_prob_mode(self, obs: Observation, endpoints: tuple[Endpoint, ...], mode: Mode) -> float:
        idx = MODES.index(mode.value)
        return float(self._log_softmax(self.mode_logits(obs, endpoints))[idx])

    def log_prob_workers(
        self, sub_queries: tuple[str, ...], history: tuple[str, ...],
        endpoints: tuple[Endpoint, ...], worker_ids: tuple[str, ...],
    ) -> list[float]:
        out: list[float] = []
        for sq, wid in zip(sub_queries, worker_ids):
            logp = self._log_softmax(self.worker_logits(sq, history, endpoints))
            idx = next(i for i, ep in enumerate(endpoints) if ep.id == wid)
            out.append(float(logp[idx]))
        return out

    # -- sampling / greedy -------------------------------------------------
    def sample_mode(
        self, obs: Observation, endpoints: tuple[Endpoint, ...],
        rng: np.random.Generator, temperature: float = 1.0,
    ) -> Mode:
        z = self.mode_logits(obs, endpoints) / max(temperature, EPS)
        idx = int(rng.choice(3, p=self._softmax(z)))
        return Mode(MODES[idx])

    def greedy_mode(self, obs: Observation, endpoints: tuple[Endpoint, ...]) -> Mode:
        idx = int(np.argmax(self.mode_logits(obs, endpoints)))
        return Mode(MODES[idx])

    def sample_workers(
        self, sub_queries: tuple[str, ...], history: tuple[str, ...],
        endpoints: tuple[Endpoint, ...], rng: np.random.Generator, temperature: float = 1.0,
    ) -> tuple[str, ...]:
        out: list[str] = []
        for sq in sub_queries:
            z = self.worker_logits(sq, history, endpoints) / max(temperature, EPS)
            idx = int(rng.choice(len(endpoints), p=self._softmax(z)))
            out.append(endpoints[idx].id)
        return tuple(out)

    def greedy_workers(
        self, sub_queries: tuple[str, ...], history: tuple[str, ...],
        endpoints: tuple[Endpoint, ...],
    ) -> tuple[str, ...]:
        out: list[str] = []
        for sq in sub_queries:
            z = self.worker_logits(sq, history, endpoints)
            out.append(endpoints[int(np.argmax(z))].id)
        return tuple(out)

    # -- routing -----------------------------------------------------------
    def route(
        self, obs: Observation, endpoints: tuple[Endpoint, ...], rng: np.random.Generator,
        temperature: float = 0.0,
    ) -> RoutingDecision:
        mode = (
            self.greedy_mode(obs, endpoints)
            if temperature <= 0.0
            else self.sample_mode(obs, endpoints, rng, temperature)
        )
        paradigm = choose_paradigm(obs.question) if mode is Mode.AGENTIC else None
        skeleton = plan_steps(mode, paradigm, obs.question)
        sub_queries = tuple(sk.query for sk in skeleton)
        workers = (
            self.greedy_workers(sub_queries, obs.history, endpoints)
            if temperature <= 0.0
            else self.sample_workers(sub_queries, obs.history, endpoints, rng, temperature)
        )
        return assemble(obs, mode, paradigm, workers)

    # -- weight access for the fitter --------------------------------------
    def get_params(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.W_mode.copy(), self.b_mode.copy(), self.w_worker.copy()

    def set_params(self, W_mode, b_mode, w_worker) -> None:
        self.W_mode = np.asarray(W_mode, dtype=float)
        self.b_mode = np.asarray(b_mode, dtype=float)
        self.w_worker = np.asarray(w_worker, dtype=float)

    def clone(self) -> "ParametricPolicy":
        other = ParametricPolicy(seed=0)
        other.set_params(*self.get_params())
        return other