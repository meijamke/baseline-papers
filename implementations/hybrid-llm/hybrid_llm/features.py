"""Offline, deterministic feature extraction for the router.

The paper (§4.1) encodes each query with DeBERTa-v3-large (300M).  That encoder
cannot run in this offline, dependency-light environment (it would require
downloading a large checkpoint and a deep-learning runtime).  The encoder is
therefore hidden behind the ``FeatureExtractor`` interface, and a deterministic
hashing character-n-gram embedding is shipped as the offline stand-in.  See
``README.md`` for the fidelity boundary this draws.
"""
from __future__ import annotations

import hashlib
from typing import Protocol


class FeatureExtractor(Protocol):
    def dim(self) -> int: ...

    def extract(self, query: str) -> list[float]: ...


def _l2_norm(vec: list[float]) -> float:
    return sum(v * v for v in vec) ** 0.5


class HashingNgramFeatures:
    """Bag-of-character-n-grams mapped to a fixed-size vector (hashing trick).

    Deterministic across runs: each n-gram is hashed with BLAKE2s into a bucket,
    counts are accumulated, then the vector is L2-normalised.  Character-level
    n-grams give the router a lexical signal that correlates with query wording
    (and, in the synthetic corpus, with query difficulty).
    """

    def __init__(self, dim: int = 256, ngram_range: tuple[int, int] = (2, 4)) -> None:
        if dim <= 0:
            raise ValueError("dim must be a positive integer")
        lo, hi = ngram_range
        if lo < 1 or hi < lo:
            raise ValueError("ngram_range must satisfy 1 <= lo <= hi")
        self._dim = dim
        self._ngram_range = (lo, hi)

    def dim(self) -> int:
        return self._dim

    def extract(self, query: str) -> list[float]:
        vec = [0.0] * self._dim
        text = " " + query.strip().lower() + " "
        lo, hi = self._ngram_range
        for n in range(lo, hi + 1):
            for i in range(len(text) - n + 1):
                gram = text[i : i + n]
                vec[self._bucket(gram)] += 1.0
        norm = _l2_norm(vec)
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def _bucket(self, gram: str) -> int:
        digest = hashlib.blake2s(gram.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self._dim
