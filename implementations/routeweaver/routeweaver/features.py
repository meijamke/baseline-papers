"""Deterministic, synthetic feature encoders for the offline parametric policy.

The trained router consumes the rendered prompt (question + anonymous worker
menu); hidden states / token logprobs are not available offline.  This module
replaces them with a fixed, hand-chosen keyword vocabulary plus a few scalar
counts, producing the fixed-size vectors that :class:`routeweaver.policy.
ParametricPolicy` scores.  The vocabulary is a *stand-in*, not a learned
representation, and carries no semantic guarantee — see README.
"""

from __future__ import annotations

import re

import numpy as np

from .types import Endpoint, Observation

# Capability keywords matched (substring) against questions and worker
# capability descriptions.  Order is part of the fixed feature layout.
KEYWORDS: tuple[str, ...] = (
    "math",
    "code",
    "cod",
    "reason",
    "logic",
    "science",
    "translat",
    "classif",
    "extract",
    "summar",
    "dialog",
    "multilingual",
    "instruct",
    "question",
    "answer",
    "program",
    "deriv",
    "proof",
    "plan",
    "planner",
    "verif",
    "critic",
    "judge",
    "search",
    "story",
    "poem",
    "fact",
    "general",
)

_SCALAR_FEATURES = 3  # token_count, sub_question_count, history_len

_MODE_DIM = len(KEYWORDS) + _SCALAR_FEATURES
_WORKER_DIM = len(KEYWORDS) + 1  # keyword overlap + shared scalar


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower())


def _keyword_vector(text: str) -> np.ndarray:
    lowered = (text or "").lower()
    vec = np.zeros(len(KEYWORDS), dtype=float)
    for i, kw in enumerate(KEYWORDS):
        vec[i] = 1.0 if kw in lowered else 0.0
    return vec


def _scalar_features(question: str, history: tuple[str, ...]) -> np.ndarray:
    words = _normalize(question).split()
    sub_questions = question.count("?") + question.count(";") + question.count("\n")
    return np.array(
        [len(words) / 100.0, min(sub_questions, 10.0) / 10.0, min(len(history), 8) / 8.0],
        dtype=float,
    )


def mode_features(obs: Observation, endpoints: tuple[Endpoint, ...]) -> np.ndarray:
    """Fixed-size vector for the mode head (``len(KEYWORDS) + 3``)."""
    q = _keyword_vector(obs.question)
    pooled = np.zeros(len(KEYWORDS), dtype=float)
    for ep in endpoints:
        pooled += _keyword_vector(ep.capabilities)
    if len(endpoints):
        pooled /= len(endpoints)
    return np.concatenate([q + pooled, _scalar_features(obs.question, obs.history)])


def worker_features(obs: Observation, endpoint: Endpoint) -> np.ndarray:
    """Fixed-size vector for the per-endpoint worker head (``len(KEYWORDS) + 1``).

    The shared scalar is a coarse "hardness" signal for the sub-query the step
    would receive (so the same endpoint can look better on easy vs. hard steps);
    callers pass the sub-query through ``obs.question``.
    """
    overlap = _keyword_vector(obs.question) * _keyword_vector(endpoint.capabilities)
    return np.concatenate([overlap, _scalar_features(obs.question, obs.history)[:1]])


MODE_DIM = _MODE_DIM
WORKER_DIM = _WORKER_DIM