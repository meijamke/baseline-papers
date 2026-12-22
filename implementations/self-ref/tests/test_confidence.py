import math

import pytest

from self_ref.confidence import (
    ConfidenceTerms,
    SyntheticConfidenceProvider,
    confidence_score,
)
from self_ref.models import Observation


def test_confidence_score_matches_definitional_ratio():
    p_cn, p_un = 0.7, 0.3
    terms = ConfidenceTerms(cn_logprob=math.log(p_cn), un_logprob=math.log(p_un))
    assert confidence_score(terms) == pytest.approx(p_cn / (p_un + p_cn))


def test_confidence_score_is_in_unit_interval():
    for a, b in [(0.0, 0.0), (5.0, -1.0), (-10.0, 3.0), (2.0, 2.0)]:
        c = confidence_score(ConfidenceTerms(a, b))
        assert 0.0 < c < 1.0


def test_confidence_score_orders_by_margin():
    hi = ConfidenceTerms(3.0, 0.0)
    lo = ConfidenceTerms(0.0, 3.0)
    assert confidence_score(hi) > 0.5 > confidence_score(lo)


def test_synthetic_provider_prefers_easy_queries():
    prov = SyntheticConfidenceProvider()
    easy = Observation("please summarize list copy", "x")
    hard = Observation("prove debug refactor", "x")
    assert confidence_score(prov.confidence(easy)) > confidence_score(prov.confidence(hard))


def test_synthetic_provider_is_deterministic():
    p1 = SyntheticConfidenceProvider()
    p2 = SyntheticConfidenceProvider()
    obs = Observation("prove summarize", "x")
    assert p1.confidence(obs) == p2.confidence(obs)