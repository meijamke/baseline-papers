"""RouterDC model: routing distribution, contrastive losses and gradients.

Notation follows arXiv:2409.19886:

* Eq. (3)  ``R(x;theta) = softmax[sim(E(x;w), k_1), ..., sim(E(x;w), k_T)]``
  where ``sim`` is cosine similarity, ``E(.;w)`` the encoder and ``k_t`` the
  learnable LLM embeddings.  Inference (Algorithm 1 line 20) takes the
  ``argmax`` of the similarities.
* Eq. (4)  sample-LLM contrastive loss: for each query the top-``K_+`` LLMs
  are positives; the bottom-``K_-`` LLMs with score < 0.5 are negatives.
* Eq. (5)  sample-sample contrastive loss: one in-cluster query is the
  positive, ``H`` out-of-cluster queries are negatives.
* Eq. (6)  total loss = sum over a batch of (L_sample-LLM + lambda * L_sample-sample).

Gradients are derived analytically (no autodiff engine) and verified against
numerical gradients in ``tests/test_losses.py``.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .encoder import FeatureExtractor


def _logsumexp_row(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    m = values.max()
    return m + math.log(float(np.exp(values - m).sum()))


def positive_negative_indices(
    scores: np.ndarray, k_pos: int, k_neg: int
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Split each row of ``scores`` into positive/negative LLM index sets.

    Positives are the indices of the top-``k_pos`` scores.  Negatives are the
    indices of the bottom-``k_neg`` scores *among LLMs with score < 0.5*
    (paper Sec. 3.3); if fewer than ``k_neg`` such LLMs exist we fall back to
    the global bottom-``k_neg`` so every query keeps a usable negative set.
    """
    scores = np.asarray(scores, dtype=np.float64)
    n, _t = scores.shape
    pos: List[np.ndarray] = []
    neg: List[np.ndarray] = []
    for i in range(n):
        s = scores[i]
        order = np.argsort(-s)  # descending
        p = order[:k_pos]
        cand = np.where(s < 0.5)[0]
        if cand.size >= k_neg:
            bottom = cand[np.argsort(s[cand])[:k_neg]]
        else:
            bottom = order[::-1][:k_neg]
        pos.append(np.asarray(p, dtype=np.int64))
        neg.append(np.asarray(bottom, dtype=np.int64))
    return pos, neg


def sample_sample_pairs(
    cluster_ids: np.ndarray, h: int, rng: np.random.Generator
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Sample the sample-sample positive/negative sets for one batch.

    Returns ``(ss_pos, ss_neg)``: ``ss_pos[i]`` is the index of one in-cluster
    query (or -1 when the cluster is a singleton), and ``ss_neg[i]`` is an
    array of up to ``h`` out-of-cluster query indices.
    """
    cluster_ids = np.asarray(cluster_ids)
    n = len(cluster_ids)
    ss_pos = np.full(n, -1, dtype=np.int64)
    ss_neg: List[np.ndarray] = []
    for i in range(n):
        in_grp = np.where((cluster_ids == cluster_ids[i]) & (np.arange(n) != i))[0]
        out_grp = np.where(cluster_ids != cluster_ids[i])[0]
        if in_grp.size == 0 or out_grp.size == 0:
            ss_neg.append(np.empty(0, dtype=np.int64))
            continue
        ss_pos[i] = int(in_grp[rng.integers(0, in_grp.size)])
        size = min(h, out_grp.size)
        ss_neg.append(rng.choice(out_grp, size=size, replace=False))
    return ss_pos, ss_neg


def _sample_llm_loss_and_grad(
    r: np.ndarray, pos: List[np.ndarray], neg: List[np.ndarray]
) -> Tuple[float, np.ndarray]:
    """Eq. (4) value and ``dL/dR`` (same shape as ``r``)."""
    n, _t = r.shape
    grad = np.zeros_like(r)
    total = 0.0
    for i in range(n):
        for tp in pos[i]:
            tp = int(tp)
            negatives = neg[i]
            if negatives.size == 0:
                continue
            denom = np.exp(r[i, tp]) + np.exp(r[i, negatives]).sum()
            total += -r[i, tp] + math.log(denom)
            grad[i, tp] += -1.0 + np.exp(r[i, tp]) / denom
            grad[i, negatives] += np.exp(r[i, negatives]) / denom
    return total, grad


def _sample_sample_loss_and_grad(
    qhat: np.ndarray,
    ss_pos: np.ndarray,
    ss_neg: List[np.ndarray],
) -> Tuple[float, np.ndarray]:
    """Eq. (5) value and ``dL/dQhat`` (same shape as ``qhat``)."""
    n, _d = qhat.shape
    grad = np.zeros_like(qhat)
    total = 0.0
    for i in range(n):
        j = int(ss_pos[i])
        negatives = ss_neg[i]
        if j < 0 or negatives.size == 0:
            continue
        z = float(qhat[i] @ qhat[j])
        r_neg = qhat[i] @ qhat[negatives].T
        denom = math.exp(z) + float(np.exp(r_neg).sum())
        total += -z + math.log(denom)
        dz = -1.0 + math.exp(z) / denom
        dneg = np.exp(r_neg) / denom
        grad[i] += dz * qhat[j] + dneg @ qhat[negatives]
        grad[j] += dz * qhat[i]
        grad[negatives] += dneg[:, None] * qhat[i][None, :]
    return total, grad


class RouterDC:
    """The RouterDC router.

    Parameters
    ----------
    endpoints:
        Candidate endpoint identifiers (the LLMs / serving targets to select
        among).  Order is stable and returned by :meth:`rank` / :meth:`route`.
    extractor:
        A :class:`~routerdc.encoder.FeatureExtractor` producing query features.
    embed_dim:
        Dimensionality ``p`` of query embeddings and LLM embeddings.
    seed:
        Seed for the random initialisation of the learnable encoder head ``W``
        and LLM embeddings ``K``.
    """

    def __init__(
        self,
        endpoints: Sequence[str],
        extractor: FeatureExtractor,
        embed_dim: int = 64,
        seed: int = 0,
    ):
        if not endpoints:
            raise ValueError("at least one endpoint is required")
        if len(set(endpoints)) != len(endpoints):
            raise ValueError("endpoint identifiers must be unique")
        self.endpoints = list(endpoints)
        self.extractor = extractor
        self.embed_dim = int(embed_dim)
        self.seed = int(seed)

        rng = np.random.default_rng(seed)
        feature_dim = extractor.dim
        # Learnable encoder head W (p x feature_dim) and LLM embeddings K (T x p).
        self.W = rng.normal(0.0, 1.0 / math.sqrt(max(feature_dim, 1)),
                            size=(self.embed_dim, feature_dim))
        self.K = rng.normal(0.0, 1.0, size=(len(self.endpoints), self.embed_dim))

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.extractor.encode(texts), dtype=np.float64)

    def _query_embeddings(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        q = features @ self.W.T
        norms = np.linalg.norm(q, axis=1, keepdims=True)
        norms[norms < 1e-8] = 1.0
        return q, q / norms

    def _llm_embeddings(self) -> np.ndarray:
        norms = np.linalg.norm(self.K, axis=1, keepdims=True)
        norms[norms < 1e-8] = 1.0
        return self.K / norms

    def similarities(self, texts: Sequence[str]) -> np.ndarray:
        """Cosine similarities ``(n, T)`` between queries and LLM embeddings."""
        features = self._encode(texts)
        _, qhat = self._query_embeddings(features)
        khat = self._llm_embeddings()
        return qhat @ khat.T

    def probabilities(self, texts: Sequence[str]) -> np.ndarray:
        """Routing distribution ``R(x; theta)``, Eq. (3), shape ``(n, T)``."""
        r = self.similarities(texts)
        r = r - r.max(axis=1, keepdims=True)
        e = np.exp(r)
        return e / e.sum(axis=1, keepdims=True)

    def route(self, text: str) -> str:
        """Argmax endpoint selection (Algorithm 1 line 20)."""
        return self.endpoints[int(np.argmax(self.similarities([text])[0]))]

    def rank(self, text: str) -> List[str]:
        """Endpoints ranked by descending similarity (the paper's argmax is the head)."""
        r = self.similarities([text])[0]
        order = np.argsort(-r)
        return [self.endpoints[int(t)] for t in order]

    def scores(self, text: str) -> Dict[str, float]:
        """Routing probability per endpoint (Eq. (3)), as a dict."""
        p = self.probabilities([text])[0]
        return {ep: float(p[t]) for t, ep in enumerate(self.endpoints)}


# ----------------------------------------------------------------------
# Public loss functions (value only; used by tests and by training).
# ----------------------------------------------------------------------
def sample_llm_loss(
    r: np.ndarray, pos: List[np.ndarray], neg: List[np.ndarray]
) -> float:
    """Eq. (4) value."""
    value, _ = _sample_llm_loss_and_grad(np.asarray(r, dtype=np.float64), pos, neg)
    return value


def sample_sample_loss(
    qhat: np.ndarray, ss_pos: np.ndarray, ss_neg: List[np.ndarray]
) -> float:
    """Eq. (5) value."""
    value, _ = _sample_sample_loss_and_grad(np.asarray(qhat, dtype=np.float64),
                                            ss_pos, ss_neg)
    return value


def total_loss(
    r: np.ndarray,
    pos: List[np.ndarray],
    neg: List[np.ndarray],
    qhat: np.ndarray,
    ss_pos: np.ndarray,
    ss_neg: List[np.ndarray],
    lam: float = 1.0,
) -> float:
    """Eq. (6) value: ``L_sample-LLM + lambda * L_sample-sample``."""
    llm = sample_llm_loss(r, pos, neg)
    ss = sample_sample_loss(qhat, ss_pos, ss_neg)
    return llm + lam * ss


# ----------------------------------------------------------------------
# Forward + backward (analytic gradients w.r.t. W and K).
# ----------------------------------------------------------------------
def loss_and_gradients(
    w: np.ndarray,
    k: np.ndarray,
    features: np.ndarray,
    scores: np.ndarray,
    cluster_ids: np.ndarray,
    k_pos: int,
    k_neg: int,
    h: int,
    lam: float,
    rng: np.random.Generator,
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """Compute the batch loss (Eq. 6, mean per sample) and analytic gradients.

    Returns ``(loss_llm, loss_ss, total, dW_dK, dW)``.
    """
    n = features.shape[0]
    if n == 0:
        raise ValueError("empty batch")

    q = features @ w.T
    qhat = _normalized(q)
    khat = _normalized(k)
    r = qhat @ khat.T  # (n, T)

    pos, neg = positive_negative_indices(scores, k_pos, k_neg)
    ss_pos, ss_neg = sample_sample_pairs(cluster_ids, h, rng)

    loss_llm, grad_r = _sample_llm_loss_and_grad(r, pos, neg)
    loss_ss, grad_ss_q = _sample_sample_loss_and_grad(qhat, ss_pos, ss_neg)

    grad_qhat = grad_r @ khat + lam * grad_ss_q  # (n, p)
    grad_khat = grad_r.T @ qhat  # (T, p)

    # Backprop through L2 normalization.
    grad_q = _unnormalize_grad(qhat, q, grad_qhat)
    grad_k = _unnormalize_grad(khat, k, grad_khat)

    dk = grad_k / n
    dw = (grad_q.T @ features) / n  # (p, feature_dim)

    total = (loss_llm + lam * loss_ss) / n
    return loss_llm / n, loss_ss / n, total, dk, dw


def _normalized(a: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    return a / norms


def _unnormalize_grad(
    unit: np.ndarray, raw: np.ndarray, g_unit: np.ndarray
) -> np.ndarray:
    """Backprop through ``unit = raw / ||raw||``.

    ``dL/d(raw) = (1/|raw|) * (g_unit - unit * (unit . g_unit))``.
    """
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    proj = (unit * g_unit).sum(axis=1, keepdims=True)
    return (g_unit - proj * unit) / norms