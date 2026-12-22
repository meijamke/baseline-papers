"""The confidence-token signal (§3.2) behind an injectable interface.

Self-REF adds two special tokens ``<CN>`` (confident) and ``<UN>`` (unconfident)
and turns their probabilities into a single continuous confidence score:

    c = P(<CN>) / (P(<UN>) + P(<CN>))            (§3.2)

The real signal comes from the fine-tuned model's output logits/log-probabilities
for those two tokens.  That source is abstracted behind ``ConfidenceProvider`` so
a real model can be plugged in with no change to routing or training code.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from .models import Observation
from .synthetic import difficulty_of

CN_TOKEN = "<CN>"
UN_TOKEN = "<UN>"


@dataclass(frozen=True)
class ConfidenceTerms:
    """Log-probability (or unnormalised logit) scores for ``<CN>`` / ``<UN>``.

    These are the two numbers a real LM exposes for the special tokens.  They may
    be raw logits or log-softmax values; ``confidence_score`` normalises them
    with the §3.2 softmax ratio, so either representation yields the same score.
    """

    cn_logprob: float
    un_logprob: float


class ConfidenceProvider(Protocol):
    """Injection point for a real model's confidence-token outputs.

    A real integration only needs to implement ``confidence``: return the output
    logits (or log-probabilities) of ``<CN>`` and ``<UN>`` for the observation's
    query/answer.  Nothing else in the routing or training code changes.
    """

    def confidence(self, observation: Observation) -> ConfidenceTerms: ...


def confidence_score(terms: ConfidenceTerms) -> float:
    """Continuous confidence ``c = P(<CN>) / (P(<UN>) + P(<CN>))`` (§3.2).

    Computed in log space for numerical stability; the result lies in ``(0, 1)``.
    """
    if terms.cn_logprob >= terms.un_logprob:
        return 1.0 / (1.0 + math.exp(terms.un_logprob - terms.cn_logprob))
    e = math.exp(terms.cn_logprob - terms.un_logprob)
    return e / (1.0 + e)


class SyntheticConfidenceProvider:
    """Deterministic, no-training stand-in for the model's confidence tokens.

    No real model is executed offline.  The ``<CN>``/``<UN>`` margin is derived
    from the *wording* of the query (hard-word fraction), which in the synthetic
    corpus correlates with answer correctness.  This is the same convention as
    Hybrid-LLM's ``SyntheticQualityScorer``: a lexical proxy, not a real signal.
    """

    def __init__(self, scale: float = 3.0) -> None:
        if scale <= 0.0:
            raise ValueError("scale must be positive")
        self.scale = scale

    def confidence(self, observation: Observation) -> ConfidenceTerms:
        d = difficulty_of(observation.query)
        # Easy queries (low difficulty) get a strong <CN> margin.
        return ConfidenceTerms(cn_logprob=0.0, un_logprob=self.scale * (2.0 * d - 1.0))