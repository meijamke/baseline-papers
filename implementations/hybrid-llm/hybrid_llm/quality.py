"""Response-quality scoring (§2.3).

The paper measures response quality ``q(z)`` with BART score [Yuan et al.,
2021].  Running the real BART-score model offline would require downloading a
large checkpoint and a deep-learning runtime (network + GPU), which this package
deliberately avoids.  The ``QualityScorer`` interface makes the metric
injectable, and a deterministic *lexical* stand-in ships for demos/tests.  It is
**not** the BART score; see ``README.md`` for the fidelity boundary.
"""
from __future__ import annotations

import re
from typing import Protocol


class QualityScorer(Protocol):
    def quality(self, response: str, reference: str) -> float: ...


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _char_ngrams(text: str, lo: int, hi: int) -> set[str]:
    t = " " + text.lower() + " "
    grams: set[str] = set()
    for n in range(lo, hi + 1):
        for i in range(len(t) - n + 1):
            grams.add(t[i : i + n])
    return grams


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return float(len(a & b)) / float(len(union))


class SyntheticQualityScorer:
    """Deterministic lexical stand-in for BART score, bounded to ``[0, 1]``.

    Combines character-n-gram overlap and token overlap with a mild length
    penalty.  It is monotonic in lexical agreement with the reference answer — a
    crude proxy for the "closeness to the ground-truth answer" that BART score
    captures — but it is not a neural quality metric.
    """

    def __init__(
        self,
        ngram_range: tuple[int, int] = (2, 4),
        ngram_weight: float = 0.6,
        token_weight: float = 0.4,
    ) -> None:
        lo, hi = ngram_range
        if lo < 1 or hi < lo:
            raise ValueError("ngram_range must satisfy 1 <= lo <= hi")
        total = ngram_weight + token_weight
        if total <= 0.0:
            raise ValueError("weights must sum to a positive value")
        self._ngram_range = (lo, hi)
        self._ngram_weight = ngram_weight / total
        self._token_weight = token_weight / total

    def quality(self, response: str, reference: str) -> float:
        if not reference.strip():
            return 1.0 if not response.strip() else 0.0
        if not response.strip():
            return 0.0
        lo, hi = self._ngram_range
        ng = _jaccard(_char_ngrams(response, lo, hi), _char_ngrams(reference, lo, hi))
        tok = _jaccard(_tokens(response), _tokens(reference))
        base = self._ngram_weight * ng + self._token_weight * tok
        length_ratio = min(len(response), len(reference)) / max(len(response), len(reference))
        return base * (0.75 + 0.25 * length_ratio)
