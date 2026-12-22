"""Offline fine-tuning of the confidence-token head (Algorithm 1, step (ii)).

The paper fine-tunes the local LM so that, alongside its answer, it emits ``<CN>``
when confident (answer correct) and ``<UN>`` when not, then reads the confidence
score off the two token probabilities (§3.2).  A key detail: "Gradients from the
incorrect answers in the unconfident samples are masked out" (§3.2).  This module
reproduces that as a tiny two-logit head with an *answer-side* parameter group
whose gradient is masked for incorrectly-answered samples.

No network, no GPU, seeded for reproducibility — the whole thing is a few dozen
floating-point parameters.
"""
from __future__ import annotations

import math
import random
from typing import Sequence

from .confidence import ConfidenceTerms, confidence_score
from .features import FeatureExtractor, HashingNgramFeatures
from .models import Observation
from .synthetic import ANSWER_VOCAB


class SelfRefModel:
    """Offline stand-in for the fine-tuned local model's confidence head.

    After ``fit`` it implements ``ConfidenceProvider`` structurally via
    ``confidence``: it returns the ``<CN>``/``<UN>`` logits for an observation.
    The confidence head has a *query-side* weight (features of the query) and an
    *answer-side* weight (one scalar per answer-token in the vocabulary), plus a
    bias, mirroring how the real confidence token is conditioned on both the
    query and the self-generated answer.
    """

    def __init__(
        self,
        extractor: FeatureExtractor | None = None,
        answer_vocab: Sequence[str] | None = None,
        seed: int = 0,
    ) -> None:
        self._extractor = extractor if extractor is not None else HashingNgramFeatures()
        self.answer_vocab = list(answer_vocab if answer_vocab is not None else ANSWER_VOCAB)
        if not self.answer_vocab:
            raise ValueError("answer_vocab must be non-empty")
        self.seed = seed
        self._dim = self._extractor.dim()
        self.w_cn = [0.0] * self._dim
        self.w_un = [0.0] * self._dim
        self.a_cn = [0.0] * len(self.answer_vocab)
        self.a_un = [0.0] * len(self.answer_vocab)
        self.b_cn = 0.0
        self.b_un = 0.0
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def answer_index(self, answer: str) -> int:
        return self.answer_vocab.index(answer)

    def _logits(self, observation: Observation) -> tuple[float, float]:
        q = self._extractor.extract(observation.query)
        i = self.answer_index(observation.answer)
        z_cn = self.b_cn + sum(w * x for w, x in zip(self.w_cn, q)) + self.a_cn[i]
        z_un = self.b_un + sum(w * x for w, x in zip(self.w_un, q)) + self.a_un[i]
        return z_cn, z_un

    def confidence(self, observation: Observation) -> ConfidenceTerms:
        if not self._fitted:
            raise RuntimeError("model is not fitted; call fit() first")
        z_cn, z_un = self._logits(observation)
        return ConfidenceTerms(cn_logprob=z_cn, un_logprob=z_un)

    def score(self, observation: Observation) -> float:
        return confidence_score(self.confidence(observation))

    def fit(
        self,
        observations: Sequence[Observation],
        labels: Sequence[bool],
        *,
        lr: float = 0.1,
        epochs: int = 500,
        mask_incorrect: bool = True,
        seed: int | None = None,
    ) -> "SelfRefModel":
        """Full-batch cross-entropy fine-tuning of the confidence token.

        ``labels[i]`` is whether the local model's answer for ``observations[i]``
        is correct (True → ``<CN>``, False → ``<UN>``).  When
        ``mask_incorrect`` is True, the gradient contribution of the *answer-side*
        parameters is masked for incorrectly-answered samples (§3.2).
        """
        if len(observations) != len(labels):
            raise ValueError("observations and labels must have equal length")
        if not observations:
            raise ValueError("cannot fit on an empty dataset")
        rng = random.Random(self.seed if seed is None else seed)
        dim = self._dim
        vocab_size = len(self.answer_vocab)
        w_cn = [rng.gauss(0.0, 0.01) for _ in range(dim)]
        w_un = [rng.gauss(0.0, 0.01) for _ in range(dim)]
        a_cn = [0.0] * vocab_size
        a_un = [0.0] * vocab_size
        b_cn = 0.0
        b_un = 0.0
        qs = [self._extractor.extract(o.query) for o in observations]
        ais = [self.answer_index(o.answer) for o in observations]
        is_correct = [bool(l) for l in labels]
        n = len(observations)
        for _ in range(epochs):
            gw_cn = [0.0] * dim
            gw_un = [0.0] * dim
            ga_cn = [0.0] * vocab_size
            ga_un = [0.0] * vocab_size
            gb_cn = 0.0
            gb_un = 0.0
            for q, ai, ok in zip(qs, ais, is_correct):
                z_cn = b_cn + sum(w * x for w, x in zip(w_cn, q)) + a_cn[ai]
                z_un = b_un + sum(w * x for w, x in zip(w_un, q)) + a_un[ai]
                p_cn, p_un = _softmax_pair(z_cn, z_un)
                y_cn = 1.0 if ok else 0.0
                g_cn = p_cn - y_cn
                g_un = p_un - (1.0 - y_cn)
                for j in range(dim):
                    gw_cn[j] += g_cn * q[j]
                    gw_un[j] += g_un * q[j]
                gb_cn += g_cn
                gb_un += g_un
                # Mask the answer-side gradient for incorrect (unconfident)
                # answers: "Gradients from the incorrect answers in the
                # unconfident samples are masked out" (§3.2).
                if ok or not mask_incorrect:
                    ga_cn[ai] += g_cn
                    ga_un[ai] += g_un
            for j in range(dim):
                w_cn[j] -= lr * gw_cn[j] / n
                w_un[j] -= lr * gw_un[j] / n
            b_cn -= lr * gb_cn / n
            b_un -= lr * gb_un / n
            for k in range(vocab_size):
                a_cn[k] -= lr * ga_cn[k] / n
                a_un[k] -= lr * ga_un[k] / n
        self.w_cn, self.w_un = w_cn, w_un
        self.a_cn, self.a_un = a_cn, a_un
        self.b_cn, self.b_un = b_cn, b_un
        self._fitted = True
        return self


def _softmax_pair(z_cn: float, z_un: float) -> tuple[float, float]:
    m = max(z_cn, z_un)
    e_cn = math.exp(z_cn - m)
    e_un = math.exp(z_un - m)
    s = e_cn + e_un
    return e_cn / s, e_un / s