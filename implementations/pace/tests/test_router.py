"""Tests for the three-level cascade selection and endpoint mapping."""

from pytest import approx

from pace import (
    Level,
    PaceRouter,
    RequestSignal,
    default_endpoints,
)


def test_cascade_selects_cache():
    r = PaceRouter()
    eps = default_endpoints()
    d = r.route(RequestSignal("q", cache_score=0.99, retrieval_score=0.0), eps)
    assert d.level is Level.CACHE
    assert d.endpoint == "edge-cache"


def test_cascade_selects_retrieval():
    r = PaceRouter()
    eps = default_endpoints()
    d = r.route(RequestSignal("q", cache_score=0.5, retrieval_score=0.9), eps)
    assert d.level is Level.RETRIEVAL
    assert d.endpoint == "edge-retrieval"


def test_cascade_selects_llm():
    r = PaceRouter()
    eps = default_endpoints()
    d = r.route(RequestSignal("q", cache_score=0.1, retrieval_score=0.1), eps)
    assert d.level is Level.LLM
    assert d.endpoint == "cloud-llm"


def test_ptfr_cache():
    r = PaceRouter()
    eps = default_endpoints()
    # L0: t_path ~= 0
    d_cache = r.route(RequestSignal("q", 0.99, 0.0, elapsed_s=0.05), eps)
    assert d_cache.ptfr_s == approx(0.05 + 0.0)
    assert d_cache.filler_shown is False


def test_pl_filler_shown_on_llm():
    r = PaceRouter()  # cold start: P(inst) = 0.3 -> filler is launched
    eps = default_endpoints()
    # L2: t_path = TTFT_hat (default 1.5), filler shown -> PL = min(0.4, t_i)
    d_llm = r.route(RequestSignal("q", 0.1, 0.1, elapsed_s=0.05), eps)
    assert d_llm.level is Level.LLM
    assert d_llm.ptfr_s == approx(0.05 + 1.5)
    assert d_llm.filler_shown is True
    assert d_llm.perceived_latency_s == approx(0.4)


def test_route_requires_endpoints():
    r = PaceRouter()
    try:
        r.route(RequestSignal("q", 0.5, 0.5), [])
    except ValueError:
        return
    raise AssertionError("expected ValueError for empty endpoint list")
