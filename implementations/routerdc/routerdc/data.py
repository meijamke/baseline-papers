"""Synthetic training data for the offline RouterDC baseline.

The paper's scores ``s_i^(t)`` (Eq. (1)/(2)) require running candidate LLMs on
each query (or their logprobs), which is unavailable offline/without a paid
API.  We therefore synthesise a labelled dataset: each query is drawn from an
artificial "topic" vocabulary, each endpoint has a seeded skill profile across
topics, and the per-query-per-endpoint score is the fraction of ``M`` simulated
correct generations (Eq. (1) with a synthetic ``evaluate``).  This is
*not* a substitute for real LLM scores — see README.md "Fidelity boundary".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Distinct vocabularies per synthetic topic so that same-topic queries share
# surface form (which the hashing encoder can pick up for clustering/similarity).
TOPICS: Dict[int, List[str]] = {
    0: ["math", "equation", "solve", "sum", "algebra", "integer"],
    1: ["biology", "cell", "gene", "protein", "enzyme", "organism"],
    2: ["physics", "motion", "force", "energy", "wave", "mass"],
    3: ["code", "function", "loop", "variable", "compiler", "stack"],
    4: ["history", "empire", "dynasty", "century", "treaty", "battle"],
    5: ["law", "clause", "statute", "verdict", "appeal", "jury"],
    6: ["finance", "bond", "dividend", "ledger", "liability", "yield"],
    7: ["medicine", "symptom", "diagnosis", "dosage", "receptor", "trial"],
}


@dataclass
class SyntheticData:
    """A labelled offline training set for RouterDC."""

    queries: List[str]
    scores: np.ndarray  # (n_queries, n_endpoints) in [0, 1]
    cluster_ids: np.ndarray  # (n_queries,) k-means cluster of each query
    endpoints: List[str]
    topics: np.ndarray  # (n_queries,) latent topic id (for evaluation only)


def _topic_words(topic: int) -> List[str]:
    return TOPICS[topic % len(TOPICS)]


def make_synthetic_data(
    *,
    n_queries: int = 240,
    endpoints: Sequence[str] = ("llm-a", "llm-b", "llm-c", "llm-d"),
    n_topics: int = 4,
    n_outputs_per_llm: int = 10,
    seed: int = 0,
    extractor=None,
    n_clusters: int = 4,
) -> SyntheticData:
    """Generate a seeded, reproducible synthetic dataset.

    Each topic ``c`` has a single clear best endpoint ``endpoints[c % T]``
    (skill boosted) plus a uniform baseline skill for everyone else, so a
    trained router has a well-defined optimum.
    """
    from .clustering import kmeans
    from .encoder import HashingFeatureExtractor

    rng = np.random.default_rng(seed)
    endpoints = list(endpoints)
    t = len(endpoints)
    n_topics = max(1, min(int(n_topics), len(TOPICS)))

    queries: List[str] = []
    topics = np.zeros(n_queries, dtype=np.int64)
    per_topic = math.ceil(n_queries / n_topics)
    i = 0
    for c in range(n_topics):
        words = _topic_words(c)
        for k in range(per_topic):
            if i >= n_queries:
                break
            chosen = [words[(k + j) % len(words)] for j in range(min(4, len(words)))]
            queries.append(" ".join(chosen) + f" instance {c}-{k}")
            topics[i] = int(c)
            i += 1

    # Skill profile: baseline uniform skill, then a strong boost for the
    # topic's designated best endpoint.
    skill = rng.uniform(0.05, 0.35, size=(t, n_topics))
    for c in range(n_topics):
        skill[c % t, c] = rng.uniform(0.85, 0.98)

    scores = np.zeros((n_queries, t), dtype=np.float64)
    for i in range(n_queries):
        c = int(topics[i])
        for tt in range(t):
            # Eq. (1): mean over M synthetic "evaluate" outcomes (Bernoulli).
            p = float(skill[tt, c])
            scores[i, tt] = float((rng.random(n_outputs_per_llm) < p).mean())

    extractor = extractor or HashingFeatureExtractor(feature_dim=512, seed=seed)
    features = extractor.encode(queries)
    cluster_ids = kmeans(features, n_clusters, seed=seed)

    return SyntheticData(
        queries=queries,
        scores=scores,
        cluster_ids=cluster_ids,
        endpoints=endpoints,
        topics=topics,
    )


def best_endpoint_per_query(data: SyntheticData) -> List[str]:
    """Ground-truth argmax endpoint for each synthetic query (``argmax_t score``)."""
    best = np.argmax(data.scores, axis=1)
    return [data.endpoints[int(b)] for b in best]