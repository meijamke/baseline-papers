"""Query representers for ConsRoute.

The paper reuses a DLM prefill — no extra encoder — and takes the ``[EOS]``
hidden state ``h_T`` as the query representation.  In an offline, No-GPU
environment that hidden state is unavailable, so we expose two implementations:

* :class:`HiddenStateRepresenter` — the paper-faithful path: it consumes a
  precomputed ``h_T`` supplied on :class:`~consroute.types.Observation`.  It is
  the *injectable* interface through which a real DLM prefill can later be
  plugged in without touching the rest of the router.
* :class:`HashFeatureRepresenter` — an offline fallback that maps ``query``
  bytes to a deterministic, fixed-width feature vector.  It exists only so the
  package runs with no model at all; it is **not** a hidden state and must not
  be presented as one (documented fidelity boundary).
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, List, Sequence

from .types import Observation


class QueryRepresenter:
    """Protocol: turn an :class:`Observation` into a real vector ``h_T``."""

    dim: int

    def encode(self, observation: Observation) -> List[float]:
        raise NotImplementedError


class HiddenStateRepresenter(QueryRepresenter):
    """Take a precomputed ``[EOS]`` hidden state from ``observation``.

    This is the paper-faithful interface: a real DLM prefill should populate
    ``Observation.representation`` with the ``[EOS]`` hidden state ``h_T``.
    """

    def __init__(self, dim: int) -> None:
        self.dim = int(dim)

    def encode(self, observation: Observation) -> List[float]:
        if observation.representation is None:
            raise ValueError(
                "observation has no precomputed representation (dim=%d); "
                "supply Observation.representation = h_T, or use an offline "
                "fallback representer" % self.dim
            )
        vec = [float(x) for x in observation.representation]
        if len(vec) != self.dim:
            raise ValueError(
                "representation width mismatch: expected %d, got %d"
                % (self.dim, len(vec))
            )
        return vec


def _hash_words(query: str, history: Iterable[str], dim: int) -> List[float]:
    """Deterministic bag-of-hashed-tokens feature vector.

    Each whitespace token is hashed (MD5) into ``dim`` buckets via a signed
    contribution, then the vector is L2-normalised.  Purely offline; a coarse
    lexical stand-in, not a semantic representation.
    """
    buckets = [0.0] * dim
    texts = [query] + [turn for turn in history] if history else [query]
    for text in texts:
        for token in str(text).split():
            digest = hashlib.md5(token.encode("utf-8")).digest()
            # One token contributes to several buckets for a denser signal.
            for k in range(4):
                idx = digest[k] % dim
                sign = 1.0 if digest[4 + k] & 0x80 == 0 else -1.0
                mag = (digest[8 + k] % 64 + 1) / 64.0
                buckets[idx] += sign * mag
    norm = math.sqrt(sum(b * b for b in buckets)) or 1.0
    return [b / norm for b in buckets]


class HashFeatureRepresenter(QueryRepresenter):
    """Offline fallback: deterministic lexical feature vector (not a hidden state)."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = int(dim)

    def encode(self, observation: Observation) -> List[float]:
        # If a real representation is supplied, we still honour the paper path
        # (the fallback only kicks in when nothing is precomputed).
        if observation.representation is not None:
            vec = [float(x) for x in observation.representation]
            if len(vec) != self.dim:
                raise ValueError(
                    "representation width mismatch: expected %d, got %d"
                    % (self.dim, len(vec))
                )
            return vec
        return _hash_words(str(observation.query), observation.history, self.dim)


def fit_normalizer(vectors: Sequence[Sequence[float]]):
    """Return ``(mean, std)`` lists for standardising feature vectors.

    A zero std is floored to 1.0 so standardisation never divides by zero by
    surprise; with a fully constant feature this degenerates to a no-op shift.
    """
    n = len(vectors)
    if n == 0:
        raise ValueError("cannot fit a normalizer on zero vectors")
    dim = len(vectors[0])
    mean = [0.0] * dim
    std = [0.0] * dim
    for vec in vectors:
        for i, v in enumerate(vec):
            mean[i] += float(v)
    for i in range(dim):
        mean[i] /= n
    for vec in vectors:
        for i, v in enumerate(vec):
            std[i] += (float(v) - mean[i]) ** 2
    for i in range(dim):
        std[i] = math.sqrt(std[i] / n)
        if std[i] < 1e-12:
            std[i] = 1.0
    return mean, std


def standardize(vec: Sequence[float], mean: Sequence[float], std: Sequence[float]) -> List[float]:
    return [(float(v) - m) / s for v, m, s in zip(vec, mean, std)]