"""Unsupervised clustering used by the sample-sample contrastive loss.

The paper reduces mDeBERTaV3 query embeddings with t-SNE and then runs k-means
into ``N`` groups.  We run k-means directly on the injectable feature vectors
(no t-SNE) — a documented fidelity simplification that still groups queries
with similar surface form.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def kmeans(
    x: np.ndarray,
    n_clusters: int,
    *,
    seed: int = 0,
    max_iter: int = 100,
    tol: float = 1e-4,
) -> np.ndarray:
    """Return a cluster id per row of ``x`` (shape ``(n,)``).

    Uses k-means++ seeding for deterministic, non-degenerate initialisation,
    followed by Lloyd iterations.  Pure NumPy, no external dependency.
    """
    x = np.asarray(x, dtype=np.float64)
    n, dim = x.shape
    if n == 0:
        raise ValueError("kmeans: x must contain at least one row")
    if n_clusters < 1 or n_clusters > n:
        n_clusters = max(1, min(n_clusters, n))
    if n_clusters == 1:
        return np.zeros(n, dtype=np.int64)

    rng = np.random.default_rng(seed)

    # --- k-means++ init ---
    centers = np.empty((n_clusters, dim), dtype=np.float64)
    first = int(rng.integers(0, n))
    centers[0] = x[first]
    dist2 = np.sum((x - centers[0]) ** 2, axis=1)
    for c in range(1, n_clusters):
        total = dist2.sum()
        if total <= 0.0:
            # Degenerate (duplicate points): pick a fresh random point.
            nxt = int(rng.integers(0, n))
        else:
            probs = dist2 / total
            nxt = int(rng.choice(n, p=probs))
        centers[c] = x[nxt]
        d2 = np.sum((x - centers[c]) ** 2, axis=1)
        dist2 = np.minimum(dist2, d2)

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max_iter):
        # assign
        d2 = (
            np.sum(x * x, axis=1)[:, None]
            - 2.0 * x @ centers.T
            + np.sum(centers * centers, axis=1)[None, :]
        )
        new_labels = np.argmin(d2, axis=1)
        # update
        new_centers = centers.copy()
        empty = False
        for c in range(n_clusters):
            members = new_labels == c
            if members.any():
                new_centers[c] = x[members].mean(axis=0)
            else:
                empty = True
        shift = np.max(np.linalg.norm(new_centers - centers, axis=1))
        centers = new_centers
        if np.array_equal(labels, new_labels) and not empty:
            break
        labels = new_labels
        if shift < tol:
            break
    else:
        labels = new_labels

    return labels
