"""Tests for volatility-aware cache admission (Eq. (11))."""

from pytest import approx

from pace import LexicalVolatilityClassifier, SemanticCache


def test_classifier():
    c = LexicalVolatilityClassifier()
    assert c.classify("what is the warranty policy") == "stable"
    assert c.classify("what are today's discounts") == "volatile"


def test_stable_insert_and_hit():
    cache = SemanticCache()
    cache.store("warranty policy", "three years", now=0.0)
    entry, score = cache.lookup("warranty policy", now=10.0)
    assert entry is not None
    assert score == approx(1.0)  # identical text -> cosine 1.0


def test_volatile_ttl_expiry():
    cache = SemanticCache(ttl_volatile=3600.0)
    cache.store("current price", "21k", now=0.0)
    entry1, _ = cache.lookup("current price", now=100.0)
    assert entry1 is not None
    entry2, _ = cache.lookup("current price", now=3601.0)
    assert entry2 is None  # expired volatile treated as miss


def test_deny_volatile_arm():
    cache = SemanticCache(deny_volatile=True)
    assert cache.store("today's deal", "x", now=0.0) is None
    assert cache.store("warranty policy", "y", now=0.0) is not None
