"""K-bit quantile tail-cost estimator (reconstruction of the paper's Eq. 8-11).

The paper maintains a K-bit grid — ``J = 2^K`` intervals — over the
per-endpoint response-length (output-token) distribution and turns it into a
*one-sided* pre-call upper cost bound that is robust to heavy tails.  We
reconstruct that mechanism as follows:

* ``fit`` / ``update`` keep an empirical reservoir of observed output lengths
  per endpoint.
* ``_refresh`` places ``J + 1`` edges at the empirical quantiles
  ``{0, 1/J, ..., 1}``, so each of the ``J`` buckets carries about ``1/J`` of
  the probability mass (this is the K-bit *quantile* grid).
* ``encode`` maps a length to its bucket index (``0 .. J-1``) — the K-bit code.
* The pre-call length bound ``estimate_length`` is the *conditional tail mean*
  ``E[L | L >= q_tail]`` (a CVaR-style upper tail), i.e. the expected length in
  the top ``(1 - q_tail)`` fraction of the distribution rather than the plain
  mean.  This is what makes the bound heavy-tail robust.
* ``cost_bound`` converts that length bound to dollars with Eq. 1.

The exact numeric form of the paper's Eq. 8-11 could not be retrieved in this
offline environment (see README "Fidelity boundary"); the structure — quantile
grid, tail estimate, one-sided pre-call cost bound — is reproduced as stated in
``notes/2611.05835-ADP-HT.md``.
"""

from __future__ import annotations

import numpy as np


class TailCostEstimator:
    def __init__(self, k_bits: int = 4, tail_quantile: float = 0.9,
                 floor: float = 1.0, reservoir: int = 100_000):
        if k_bits < 1:
            raise ValueError("k_bits must be >= 1")
        if not 0.0 < tail_quantile < 1.0:
            raise ValueError("tail_quantile must be in (0, 1)")
        self.k_bits = int(k_bits)
        self.J = 1 << self.k_bits
        self.tail_quantile = float(tail_quantile)
        self.floor = float(floor)
        self.reservoir = int(reservoir)
        self._samples: dict[str, list] = {}
        self._edges: dict[str, np.ndarray] = {}
        self._tail_mean: dict[str, float] = {}
        self._dirty: set = set()

    # -- fitting / updates -------------------------------------------------
    def fit(self, endpoint_id: str, output_lengths) -> None:
        vals = [max(float(v), self.floor) for v in output_lengths]
        self._samples[endpoint_id] = vals[-self.reservoir:]
        self._dirty.add(endpoint_id)

    def update(self, endpoint_id: str, output_length: float) -> None:
        samples = self._samples.setdefault(endpoint_id, [])
        samples.append(max(float(output_length), self.floor))
        if len(samples) > self.reservoir:
            del samples[: len(samples) - self.reservoir]
        self._dirty.add(endpoint_id)

    # -- internals ---------------------------------------------------------
    def _refresh(self, endpoint_id: str) -> None:
        samples = self._samples.get(endpoint_id, [])
        if not samples:
            self._edges[endpoint_id] = np.array([self.floor], dtype=float)
            self._tail_mean[endpoint_id] = self.floor
            return
        arr = np.asarray(samples, dtype=float)
        probs = np.linspace(0.0, 1.0, self.J + 1)
        edges = np.quantile(arr, probs)
        self._edges[endpoint_id] = _strictly_increasing(edges)
        q = float(np.quantile(arr, self.tail_quantile))
        tail = arr[arr >= q]
        self._tail_mean[endpoint_id] = float(tail.mean()) if tail.size else q
        self._dirty.discard(endpoint_id)

    def _ensure(self, endpoint_id: str) -> None:
        if endpoint_id in self._dirty or endpoint_id not in self._edges:
            self._refresh(endpoint_id)

    # -- queries -----------------------------------------------------------
    def edges(self, endpoint_id: str) -> np.ndarray:
        self._ensure(endpoint_id)
        return self._edges[endpoint_id]

    def bucket_count(self) -> int:
        return self.J

    def encode(self, endpoint_id: str, output_length: float) -> int:
        """K-bit bucket index (``0 .. J-1``) for a length."""
        self._ensure(endpoint_id)
        edges = self._edges[endpoint_id]
        idx = int(np.searchsorted(edges, float(output_length), side="right")) - 1
        return int(min(max(idx, 0), self.J - 1))

    def estimate_length(self, endpoint_id: str) -> float:
        """Pre-call one-sided upper length bound (conditional tail mean)."""
        self._ensure(endpoint_id)
        return self._tail_mean[endpoint_id]

    def cost_bound(self, endpoint, input_tokens: float) -> float:
        out = self.estimate_length(endpoint.id)
        return endpoint.cost(input_tokens, out)


def _strictly_increasing(edges: np.ndarray) -> np.ndarray:
    out = [edges[0]]
    for v in edges[1:]:
        if v > out[-1]:
            out.append(v)
    return np.asarray(out, dtype=float)