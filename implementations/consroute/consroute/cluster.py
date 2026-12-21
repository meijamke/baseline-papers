"""K-means clustering with the elbow method — per-cluster ``(tau1, tau2)``.

The paper clusters queries with K-means (the elbow method picks ``K``) and
learns a threshold pair per cluster.  This module implements deterministic
Lloyd's K-means and a Kneedle-style elbow selector, in pure Python.
"""

from __future__ import annotations

import math
import random
from typing import List, Sequence, Tuple


def _sq_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((float(x) - float(y)) ** 2 for x, y in zip(a, b))


def kmeans(
    vectors: Sequence[Sequence[float]],
    k: int,
    seed: int = 0,
    max_iter: int = 300,
    n_init: int = 10,
) -> Tuple[List[int], float, List[List[float]]]:
    """Deterministic Lloyd's algorithm.

    Returns ``(assignments, inertia, centroids)`` where ``centroids`` are the
    ``k`` cluster means of the lowest-inertia run.  Centroids are needed at
    inference to assign a new query to its cluster.
    """
    n = len(vectors)
    if n == 0:
        raise ValueError("kmeans received zero vectors")
    if not (1 <= k <= n):
        raise ValueError(f"k must satisfy 1 <= k <= n (got k={k}, n={n})")
    rng = random.Random(seed)
    best_assign = None
    best_centroids = None
    best_inertia = math.inf
    for _ in range(n_init):
        # Random centroid initialisation (k distinct points).
        indices = list(range(n))
        rng.shuffle(indices)
        centroids = [list(vectors[i]) for i in indices[:k]]
        assign = [0] * n
        for _ in range(max_iter):
            changed = False
            for i, vec in enumerate(vectors):
                c = min(range(k), key=lambda c: _sq_dist(vec, centroids[c]))
                if assign[i] != c:
                    assign[i] = c
                    changed = True
            # recompute centroids
            sums = [[0.0] * len(vectors[0]) for _ in range(k)]
            counts = [0] * k
            for i, vec in enumerate(vectors):
                counts[assign[i]] += 1
                for d, v in enumerate(vec):
                    sums[assign[i]][d] += float(v)
            for c in range(k):
                if counts[c]:
                    centroids[c] = [s / counts[c] for s in sums[c]]
            if not changed:
                break
        inertia = sum(_sq_dist(vectors[i], centroids[assign[i]]) for i in range(n))
        if inertia < best_inertia:
            best_inertia = inertia
            best_assign = assign
            best_centroids = [list(c) for c in centroids]
    return best_assign, best_inertia, best_centroids


def nearest_centroid(vec: Sequence[float], centroids: Sequence[Sequence[float]]) -> int:
    return int(min(range(len(centroids)), key=lambda c: _sq_dist(vec, centroids[c])))


def _inertias(vectors: Sequence[Sequence[float]], k_max: int, seed: int) -> List[float]:
    return [kmeans(vectors, k, seed=seed)[1] for k in range(1, k_max + 1)]


def elbow_k(vectors: Sequence[Sequence[float]], k_max: int, seed: int = 0) -> int:
    """Pick ``K`` by the elbow (Kneedle-style, maximum distance from the line).

    Inertia is normalised to ``[0, 1]`` over ``k = 1..k_max``; the chosen ``K``
    is the point of maximum perpendicular distance from the line joining the
    first and last inertia values.  Deterministic given ``seed``.  The paper
    only says "elbow 定 K", so this is one standard, faithful reading.
    """
    n = len(vectors)
    k_max = min(k_max, n)
    if k_max <= 1:
        return 1
    inertias = _inertias(vectors, k_max, seed)
    y_first, y_last = inertias[0], inertias[-1]
    span = (y_last - y_first) or 1.0
    x_last = float(k_max - 1)
    best_k, best_dist = 1, -1.0
    for idx, inertia in enumerate(inertias):
        y = (inertia - y_first) / span
        x = float(idx)
        # distance from point (x, y) to the line through (0,0) and (x_last, 1)
        # line: y = x / x_last  => dist = |y - x/x_last| / sqrt(1 + 1/x_last^2)
        dist = abs(y - x / x_last) / math.sqrt(1.0 + 1.0 / (x_last * x_last))
        if dist > best_dist:
            best_dist = dist
            best_k = idx + 1
    return best_k


def assign_cluster(vectors: Sequence[Sequence[float]], assignments: Sequence[int]):
    """Group vector indices by cluster id (deterministic order by index)."""
    groups: dict = {}
    for i, c in enumerate(assignments):
        groups.setdefault(int(c), []).append(i)
    return [groups[c] for c in sorted(groups)]