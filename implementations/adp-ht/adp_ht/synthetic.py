"""Synthetic, seeded data generators for offline fitting and testing.

These produce synthetic task features, candidate endpoints, replay histories and
an injected outcome model, so the router can be exercised end-to-end without a
network or a real model.  Nothing here is meant to stand in for real benchmark
traces; it is labelled synthetic test data only (see README "Fidelity
boundary").
"""

from __future__ import annotations

import numpy as np

from .types import Endpoint, HistoryEntry, Observation


def make_endpoints(specs=None):
    """Build candidate endpoints from ``(id, price_in, price_out)`` specs.

    The default three endpoints form a cheap/small -> expensive/large ladder.
    """
    if specs is None:
        specs = [
            ("small", 0.1, 0.2),
            ("medium", 0.3, 0.6),
            ("large", 0.8, 1.6),
        ]
    return [Endpoint(str(n), float(pi), float(po)) for n, pi, po in specs]


def make_observations(n_tasks: int, feature_dim: int = 4, seed: int = 0,
                      input_tokens: float = 64.0):
    rng = np.random.default_rng(seed)
    obs = []
    for i in range(n_tasks):
        x = rng.normal(0.0, 1.0, size=feature_dim)
        obs.append(Observation(task_id=f"t{i}", features=x,
                               input_tokens=input_tokens))
    return obs


def make_history(endpoints, n_tasks: int, feature_dim: int = 4, seed: int = 0):
    """Replay trajectories: random (task, endpoint) calls with a correlated
    solve label and heavy-tailed output length, for offline fitting."""
    rng = np.random.default_rng(seed)
    w_true = _w_true(feature_dim)
    entries = []
    for _ in range(n_tasks):
        x = rng.normal(0.0, 1.0, size=feature_dim)
        ep = endpoints[int(rng.integers(0, len(endpoints)))]
        difficulty = float(np.dot(w_true, x))
        p = float(_sigmoid(difficulty + _capability(ep)))
        solved = bool(rng.random() < p)
        out = _heavy_tail_length(rng, difficulty, ep)
        entries.append(HistoryEntry(features=x, endpoint_id=ep.id,
                                    input_tokens=64.0, output_tokens=out,
                                    solved=solved))
    return entries


def make_outcome_fn(feature_dim: int = 4, seed: int = 0):
    """Return ``outcome_fn(endpoint, observation) -> (output_tokens, solved)``.

    The returned closure is seeded, so two routers given the same seed and the
    same observation/endpoint stream see identical outcomes.
    """
    rng = np.random.default_rng(seed)
    w_true = _w_true(feature_dim)

    def outcome(endpoint: Endpoint, observation: Observation):
        x = np.asarray(observation.features, dtype=float).reshape(-1)
        difficulty = float(np.dot(w_true, x))
        p = float(_sigmoid(difficulty + _capability(endpoint)))
        solved = bool(rng.random() < p)
        out = _heavy_tail_length(rng, difficulty, endpoint)
        return out, solved

    return outcome


def _w_true(feature_dim: int) -> np.ndarray:
    return np.linspace(-1.0, 1.0, feature_dim)


def _sigmoid(z) -> float:
    z = float(z)
    return 1.0 / (1.0 + float(np.exp(-max(min(z, 50.0), -50.0))))


def _capability(endpoint: Endpoint) -> float:
    # expensive endpoints are more capable -> routing is non-trivial
    return 2.5 * float(np.log1p(endpoint.price_out))


def _heavy_tail_length(rng, difficulty: float, endpoint: Endpoint) -> float:
    # harder tasks and more verbose (pricier) models tend to produce longer
    # responses; the log-normal noise provides the heavy right tail that the
    # K-bit tail-cost estimator is meant to be robust against.
    base = 30.0 + 12.0 * max(0.0, difficulty) + 20.0 * float(np.log1p(endpoint.price_out))
    out = base * rng.lognormal(mean=0.0, sigma=0.9)
    return float(max(out, 1.0))