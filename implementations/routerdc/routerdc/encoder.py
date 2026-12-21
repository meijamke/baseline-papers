"""Query feature extraction.

RouterDC maps a query ``x`` to an embedding ``E(x; w)`` with a small language
model (mDeBERTaV3-base in the paper).  That pretrained model is not available
offline, so the encoder is an injectable interface: users who can supply a real
sentence encoder implement :class:`FeatureExtractor` and pass it in.  The
default :class:`HashingFeatureExtractor` is a deterministic bag-of-hashing
followed by L2 normalization that needs no network, no model weights and no
GPU.  See README.md "Fidelity boundary".
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from typing import List, Sequence

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _stable_hash(token: str, seed: int) -> int:
    """A process-stable hash (Python's builtin ``hash`` is randomized)."""
    digest = hashlib.blake2b(
        (str(seed) + "\x00" + token).encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big", signed=False)


class FeatureExtractor(ABC):
    """Interface for turning query texts into fixed-size feature vectors.

    Implementations must be deterministic for a fixed ``seed`` so that routing
    decisions and training are reproducible.
    """

    @property
    @abstractmethod
    def dim(self) -> int:
        """Dimensionality of the feature vectors produced by :meth:`encode`."""

    @abstractmethod
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(n, dim)`` float array, one unit-norm row per text."""


class HashingFeatureExtractor(FeatureExtractor):
    """Deterministic, offline feature extractor.

    Each token is hashed into ``feature_dim`` buckets (bag-of-hashing) and the
    resulting count vector is L2-normalized.  Token order is ignored and there
    is no learned embedding; this is a *degraded* stand-in for the paper's
    mDeBERTaV3-base encoder, chosen so the whole pipeline runs offline and is
    seed-reproducible.  A real sentence encoder can be injected instead.
    """

    def __init__(self, feature_dim: int = 512, seed: int = 0):
        if feature_dim < 1:
            raise ValueError("feature_dim must be >= 1")
        self._feature_dim = int(feature_dim)
        self._seed = int(seed)

    @property
    def dim(self) -> int:
        return self._feature_dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        n = len(texts)
        out = np.zeros((n, self._feature_dim), dtype=np.float64)
        for i, text in enumerate(texts):
            for token in _tokenize(text):
                bucket = _stable_hash(token, self._seed) % self._feature_dim
                out[i, bucket] += 1.0
        # L2-normalize each row; zero vectors stay zero (with a safe epsilon).
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        return out / norms

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"HashingFeatureExtractor(feature_dim={self._feature_dim}, "
            f"seed={self._seed})"
        )
