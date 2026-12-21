"""RouterDC: Query-Based Router by Dual Contrastive Learning (arXiv:2409.19886).

A pure-Python, offline reference implementation of the RouterDC router.
Candidate endpoints are a list of endpoint identifiers; the router encodes a
query, scores it against one learnable embedding per endpoint via cosine
similarity + softmax, and returns the argmax endpoint (or a ranking).

The paper's encoder is mDeBERTaV3-base; that model is not downloadable/usable
in this offline baseline, so the query encoder is an injectable interface with
a deterministic hashing-based fallback.  See README.md for the fidelity
boundary.
"""

from .encoder import FeatureExtractor, HashingFeatureExtractor
from .clustering import kmeans
from .data import SyntheticData, best_endpoint_per_query, make_synthetic_data
from .model import (
    RouterDC,
    positive_negative_indices,
    sample_llm_loss,
    sample_sample_loss,
    total_loss,
)
from .training import Adam, fit

__all__ = [
    "FeatureExtractor",
    "HashingFeatureExtractor",
    "kmeans",
    "SyntheticData",
    "make_synthetic_data",
    "best_endpoint_per_query",
    "RouterDC",
    "positive_negative_indices",
    "sample_llm_loss",
    "sample_sample_loss",
    "total_loss",
    "Adam",
    "fit",
]

__version__ = "0.1.0"