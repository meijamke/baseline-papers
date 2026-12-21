"""Injectable scoring interface for cache similarity and retrieval relevance.

The paper embeds the query once and reuses the vector for both the semantic
cache lookup and the retrieval search, with a real sentence encoder and
vector store.  Those are offline-unavailable, so PACE exposes a ``ScoreProvider``
interface.  The default ``HashingScoreProvider`` is a deterministic
bag-of-token hashing + cosine similarity: it works on surface lexical overlap
only and understands **no semantics** (see README fidelity boundary).
"""

from __future__ import annotations

import math
import re
import zlib

_FEATURE_BINS = 1 << 16
_TOKEN_RX = re.compile(r"[a-z0-9]+")


class ScoreProvider:
    """Produces the two [0, 1] scores the cascade consumes."""

    def cache_similarity(self, query: str, candidate: str) -> float:
        raise NotImplementedError

    def retrieval_relevance(self, query: str, passage: str) -> float:
        raise NotImplementedError


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RX.findall(text.lower())


class HashingScoreProvider(ScoreProvider):
    """Deterministic bag-of-hashing cosine similarity (offline fallback)."""

    def __init__(self, seed: int = 0) -> None:
        # ``seed`` shifts the feature bins; the hash itself is deterministic,
        # so the same seed always yields the same scores.
        self.seed = seed

    def _features(self, text: str) -> dict[int, float]:
        vec: dict[int, float] = {}
        for tok in _tokenize(text):
            h = zlib.crc32(tok.encode("utf-8")) & 0xFFFFFFFF
            idx = (h + self.seed) % _FEATURE_BINS
            vec[idx] = vec.get(idx, 0.0) + 1.0
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}

    def _cosine(self, a: dict[int, float], b: dict[int, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(v * b.get(k, 0.0) for k, v in a.items())
        return max(0.0, min(1.0, dot))

    def cache_similarity(self, query: str, candidate: str) -> float:
        return self._cosine(self._features(query), self._features(candidate))

    def retrieval_relevance(self, query: str, passage: str) -> float:
        return self._cosine(self._features(query), self._features(passage))
