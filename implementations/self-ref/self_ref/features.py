"""Deterministic hashed character n-gram features for the offline router.

Self-REF's confidence token sits on top of whatever LM generates the answer.  In
this offline reference implementation the local model's text encoder is a
lightweight hashing n-gram embedding (the same convention as the Hybrid-LLM
implementation in this repository).  Swapping in a real encoder only changes the
``FeatureExtractor``; the routing and fine-tuning code is unchanged.
"""
from __future__ import annotations

import hashlib
from typing import Protocol


class FeatureExtractor(Protocol):
    def dim(self) -> int: ...

    def extract(self, text: str) -> list[float]: ...


def _l2_norm(vec: list[float]) -> float:
    return sum(v * v for v in vec) ** 0.5


class HashingNgramFeatures:
    """Bag-of-character-n-grams hashed into a fixed-size, L2-normalised vector.

    Deterministic across runs: each character n-gram is hashed with BLAKE2s into
    a bucket, counts are accumulated, then the vector is L2-normalised.
    """

    def __init__(self, dim: int = 128, ngram_range: tuple[int, int] = (2, 4)) -> None:
        if dim <= 0:
            raise ValueError("dim must be a positive integer")
        lo, hi = ngram_range
        if lo < 1 or hi < lo:
            raise ValueError("ngram_range must satisfy 1 <= lo <= hi")
        self._dim = dim
        self._ngram_range = (lo, hi)

    def dim(self) -> int:
        return self._dim

    def extract(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        t = " " + text.strip().lower() + " "
        lo, hi = self._ngram_range
        for n in range(lo, hi + 1):
            for i in range(len(t) - n + 1):
                vec[self._bucket(t[i : i + n])] += 1.0
        norm = _l2_norm(vec)
        if norm > 0.0:
            return [v / norm for v in vec]
        return vec

    def _bucket(self, gram: str) -> int:
        digest = hashlib.blake2s(gram.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self._dim