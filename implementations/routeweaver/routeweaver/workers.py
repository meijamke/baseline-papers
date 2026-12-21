"""The frozen six-worker pool and fixed reference price table.

Values are transcribed from the official RouteWeaver repository
(``github.com/LaughKing/RouteWeaver``, Apache-2.0):

* ``routing/worker_alias.py`` — anonymous ids + capability descriptions
  (``alias-v1-2026-09-12``).
* ``rewards/cost_model.py`` + ``configs/cost_ref.json`` — the fixed reference
  price table (``fixed-reference-2026-09-20``, the paper's "Table 7") and the
  frozen cost normalizer ``C_ref`` (P95 of per-trajectory worker cost over
  1024 reference rollouts).

The router prompt shows only ``id`` + ``capabilities``; model names and prices
are never in the policy's observation.  We keep prices on the :class:`Endpoint`
object because the cost model (``cost.py``) and reward (``reward.py``) need
them, matching the official separation ("the only place a worker's identity
lives" is the channel config).
"""

from __future__ import annotations

from .types import Endpoint

# Fixed reference prices, USD per million tokens (input, output) — "Table 7".
# Source: configs/cost_ref.json in the official repository.
_FIXED_PRICES = {
    "worker_1": (0.02, 0.05),
    "worker_2": (0.02, 0.05),
    "worker_3": (0.10, 0.30),
    "worker_4": (0.119, 0.20),
    "worker_5": (0.10, 0.32),
    "worker_6": (0.10, 0.40),
}

# Anonymous capability descriptions, source: routing/worker_alias.py.
_CAPABILITIES = {
    "worker_1": (
        "Dense language model with 8.2B parameters. Supports multilingual "
        "instruction following, dialogue, mathematical and logical reasoning, "
        "and code generation."
    ),
    "worker_2": (
        "Dense language model with 8B parameters. Instruction-tuned for "
        "multilingual dialogue, with capabilities in general reasoning, text "
        "generation, and coding."
    ),
    "worker_3": (
        "Mixture-of-experts language model with 30.5B total and 3.3B active "
        "parameters. Supports instruction following, text comprehension, "
        "logical reasoning, mathematics, science, and coding."
    ),
    "worker_4": (
        "Dense language model in the 27B parameter class. Supports multilingual "
        "question answering, summarization, reasoning, mathematical problem "
        "solving, and code generation."
    ),
    "worker_5": (
        "Dense language model with 70B parameters. Instruction-tuned for "
        "multilingual dialogue, with capabilities in reasoning, instruction "
        "following, and text and code generation."
    ),
    "worker_6": (
        "Sparse mixture-of-experts model with undisclosed parameter counts. "
        "Supports translation, classification, information extraction, coding, "
        "mathematics, and reasoning."
    ),
}

# Frozen cost normalizer (USD), source: configs/cost_ref.json.
C_REF = 0.0070716653

WORKER_POOL: tuple[Endpoint, ...] = tuple(
    Endpoint(
        id=wid,
        capabilities=_CAPABILITIES[wid],
        input_price_per_1m=_FIXED_PRICES[wid][0],
        output_price_per_1m=_FIXED_PRICES[wid][1],
    )
    for wid in sorted(_FIXED_PRICES)
)

_BY_ID = {w.id: w for w in WORKER_POOL}


def worker_by_id(worker_id: str) -> Endpoint | None:
    """Case-insensitive exact-match lookup in the frozen pool."""
    return _BY_ID.get(str(worker_id).strip().lower())
