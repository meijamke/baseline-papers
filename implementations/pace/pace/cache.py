"""Volatility-aware semantic-cache admission (arXiv 2609.10372, Section III-E).

Eq. (11): ``store(q, a)`` follows a differentiated rule driven by a lexical
volatility prior ``vol(q) in {stable, volatile}``:

    reject,                 volatile and the deny arm is on
    insert with TTL_v,      volatile   (default TTL_v = 3600 s)
    insert (LRU/LFU),       stable

At lookup time an expired volatile entry is treated as a miss (a "stale
reject").  The classifier is a regex over volatility-indicative tokens; it is
one *instantiation* of the ``vol(q) -> {stable, volatile}`` interface.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .scores import HashingScoreProvider, ScoreProvider

_VOLATILE_PATTERN = re.compile(
    r"price|prices|promotion|discount|deal|offer|inventory|stock|today|now|current",
    re.IGNORECASE,
)


class VolatilityClassifier:
    """Classify a query as ``"stable"`` or ``"volatile"``."""

    def classify(self, query: str) -> str:
        raise NotImplementedError


class LexicalVolatilityClassifier(VolatilityClassifier):
    """Regex prior over volatility-indicative tokens (the paper's default)."""

    def classify(self, query: str) -> str:
        return "volatile" if _VOLATILE_PATTERN.search(query) else "stable"


@dataclass
class CacheEntry:
    query: str
    answer: str
    volatility: str
    admitted_at: float


class SemanticCache:
    """A minimal semantic cache demonstrating Eq. (11)."""

    def __init__(
        self,
        *,
        ttl_volatile: float = 3600.0,
        deny_volatile: bool = False,
        scorer: ScoreProvider | None = None,
        classifier: VolatilityClassifier | None = None,
    ) -> None:
        self.ttl_volatile = ttl_volatile
        self.deny_volatile = deny_volatile
        self.scorer = scorer or HashingScoreProvider()
        self.classifier = classifier or LexicalVolatilityClassifier()
        self._entries: list[CacheEntry] = []

    def store(self, query: str, answer: str, now: float) -> CacheEntry | None:
        """Eq. (11): differentiated admission; ``None`` means rejected."""
        vol = self.classifier.classify(query)
        if vol == "volatile" and self.deny_volatile:
            return None
        entry = CacheEntry(query, answer, vol, now)
        self._entries.append(entry)
        return entry

    def _expired(self, entry: CacheEntry, now: float) -> bool:
        return entry.volatility == "volatile" and (now - entry.admitted_at) > self.ttl_volatile

    def lookup(self, query: str, now: float) -> tuple[CacheEntry | None, float]:
        """Return ``(best unexpired entry, its similarity score)``.

        Expired volatile entries are skipped, i.e. treated as misses.
        """
        best: CacheEntry | None = None
        best_score = -1.0
        for entry in self._entries:
            if self._expired(entry, now):
                continue
            score = self.scorer.cache_similarity(query, entry.query)
            if score > best_score:
                best, best_score = entry, score
        return best, best_score
