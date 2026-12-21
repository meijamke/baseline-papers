"""Deterministic synthetic dataset + default endpoint pair.

The real paper trains on MixInstruct with real DeBERTa/BART signals.  Offline,
we generate a synthetic query corpus whose *text wording* encodes a latent
"difficulty", which in turn drives the quality gap between a synthetic small and
large model.  Everything is seeded, so training and routing are reproducible.
See ``README.md`` for the fidelity boundary.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .models import LARGE_TIER, SMALL_TIER, Endpoint

EASY_WORDS = (
    "summarize",
    "list",
    "copy",
    "repeat",
    "capitalize",
    "renumber",
    "quote",
    "simplify",
)
HARD_WORDS = (
    "prove",
    "debug",
    "refactor",
    "synthesize",
    "deduce",
    "optimize",
    "disambiguate",
    "reconcile",
)
REFERENCE_TOKENS = (
    "the",
    "quick",
    "brown",
    "fox",
    "jumps",
    "over",
    "the",
    "lazy",
    "dog",
    "and",
    "returns",
    "an",
    "answer",
)
DISTRACTORS = ("zzz", "xx", "nonsense", "??", "blank", "oops", "filler")


@dataclass(frozen=True)
class SyntheticExample:
    query: str
    reference: str
    small_response: str
    large_response: str
    difficulty: float


def _corrupt(tokens: list[str], fraction: float, rng: random.Random) -> str:
    """Replace each token with a distractor independently with prob. ``fraction``."""
    out = []
    for tok in tokens:
        if rng.random() < fraction:
            out.append(rng.choice(DISTRACTORS))
        else:
            out.append(tok)
    return " ".join(out)


def make_synthetic_data(
    n: int = 200,
    seed: int = 0,
    query_tokens: int = 6,
) -> list[SyntheticExample]:
    """Build ``n`` seeded queries with difficulty-correlated model responses.

    Difficulty is the fraction of hard words in the query.  The small model's
    response is corrupted in proportion to the difficulty (so easy queries get
    high-quality small responses), while the large model's response is only
    mildly corrupted regardless of difficulty.
    """
    if n < 1:
        raise ValueError("n must be positive")
    if query_tokens < 1:
        raise ValueError("query_tokens must be positive")
    rng = random.Random(seed)
    easy = list(EASY_WORDS)
    hard = list(HARD_WORDS)
    reference = " ".join(REFERENCE_TOKENS)
    examples: list[SyntheticExample] = []
    for _ in range(n):
        words = []
        for _ in range(query_tokens):
            if rng.random() < 0.5:
                words.append(rng.choice(easy))
            else:
                words.append(rng.choice(hard))
        difficulty = sum(1 for w in words if w in hard) / query_tokens
        examples.append(
            SyntheticExample(
                query=" ".join(words),
                reference=reference,
                small_response=_corrupt(list(REFERENCE_TOKENS), difficulty, rng),
                large_response=_corrupt(list(REFERENCE_TOKENS), 0.05, rng),
                difficulty=difficulty,
            )
        )
    return examples


def make_default_candidates() -> list[Endpoint]:
    """The two default endpoints.

    ``cost_per_token``/``seconds_per_step`` are bench-side reporting values only;
    the paper's decision rule ignores them (cost = fraction routed to small).
    """
    return [
        Endpoint(name="small", tier=SMALL_TIER, cost_per_token=1.0, seconds_per_step=0.5),
        Endpoint(name="large", tier=LARGE_TIER, cost_per_token=10.0, seconds_per_step=8.0),
    ]