"""Offline synthetic data for fitting and testing.

The paper's training signal (DLM prefill hidden state, a Qwen3-Reranker-4B
similarity label, or a DeepSeek-V3 judge) is unavailable offline.  This module
generates a deterministic, seeded surrogate so the package runs and its tests
are reproducible, without pretending to be real data.

Generative model (seeded RNG, fully deterministic given ``seed``):

* a latent per-query difficulty ``d`` in ``[0, 1]``;
* a feature vector ``h`` whose first two coordinates are ``[d, 1 - d]`` plus
  deterministic pseudo-noise (so the MLP has a learnable signal);
* consistency label ``y = 0.35 + 0.6 * (1 - d) + noise`` (easy query -> high
  device/strong-model consistency);
* per-tier ground truth correctness:  cloud ~0.95 constant, edge and device
  degrade with difficulty, device matches the consistency label;
* per-tier end-to-end latency  (device < edge < cloud, base + per-token) and
  token counts, so cost grows device -> edge -> cloud.
"""

from __future__ import annotations

import random
from typing import List, Sequence

from .types import Endpoint, TIER_ORDER, TierOutcome, TrainingSample


def default_endpoints() -> List[Endpoint]:
    """Three-tier topology mirroring the paper (device/edge/cloud).

    Activated parameters follow the paper's MoE note (CLM ~37B activated);
    device/edge are smaller illustrative values.  Latency is base + per-token,
    increasing device -> edge -> cloud.
    """
    return [
        Endpoint(name="device-dlm", tier="device", activated_params=1.0,
                 base_latency_ms=20.0, per_token_latency_ms=0.5),
        Endpoint(name="edge-elm", tier="edge", activated_params=7.0,
                 base_latency_ms=90.0, per_token_latency_ms=2.0),
        Endpoint(name="cloud-clm", tier="cloud", activated_params=37.0,
                 base_latency_ms=220.0, per_token_latency_ms=5.0),
    ]


def generate_samples(
    endpoints: Sequence[Endpoint],
    n: int,
    dim: int = 8,
    seed: int = 0,
) -> List[TrainingSample]:
    """Generate ``n`` deterministic synthetic training samples."""
    by_tier = {e.tier: e for e in endpoints}
    if set(by_tier) != set(TIER_ORDER):
        raise ValueError("need exactly one endpoint per tier (device/edge/cloud)")
    rng = random.Random(seed)
    samples: List[TrainingSample] = []
    for i in range(n):
        d = rng.random()  # latent difficulty, 0 = easy -> 1 = hard
        # feature vector: the first coordinates carry the learnable signal; the
        # remaining dims are small deterministic pseudo-noise so clustering
        # follows difficulty (the paper's clusters are over meaningful h_T).
        rep = [d, 1.0 - d] + [rng.uniform(-0.05, 0.05) for _ in range(dim - 2)]
        consistency = _clip(0.35 + 0.60 * (1.0 - d) + rng.uniform(-0.05, 0.05))
        n_tokens = rng.randint(64, 256)
        outcomes = {}
        for tier in TIER_ORDER:
            ep = by_tier[tier]
            if tier == "cloud":
                correctness = _clip(0.95 + rng.uniform(-0.02, 0.02))
            elif tier == "edge":
                correctness = _clip(0.55 + 0.40 * (1.0 - d) + rng.uniform(-0.06, 0.06))
            else:  # device, correlates with the consistency label
                correctness = _clip(consistency + rng.uniform(-0.04, 0.04))
            latency_ms = ep.base_latency_ms + ep.per_token_latency_ms * n_tokens
            outcomes[tier] = TierOutcome(
                correctness=correctness,
                latency_ms=latency_ms,
                n_tokens=n_tokens,
                activated_params=ep.activated_params,
            )
        samples.append(
            TrainingSample(
                representation=tuple(rep),
                consistency=consistency,
                outcomes=outcomes,
            )
        )
    return samples


def _clip(x: float) -> float:
    return min(1.0, max(0.0, x))