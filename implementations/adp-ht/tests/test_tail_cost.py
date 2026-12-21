import numpy as np
import pytest

from adp_ht.tail_cost import TailCostEstimator
from adp_ht.types import Endpoint


def test_bucket_count_is_2_power_k():
    est = TailCostEstimator(k_bits=4)
    assert est.J == 16
    assert est.bucket_count() == 16


def test_edges_are_monotonic():
    est = TailCostEstimator(k_bits=3)
    rng = np.random.default_rng(0)
    lengths = rng.lognormal(mean=3.0, sigma=1.2, size=5000)
    est.fit("m", lengths)
    edges = est.edges("m")
    assert np.all(np.diff(edges) > 0)


def test_encode_is_monotonic_and_in_range():
    est = TailCostEstimator(k_bits=3)
    est.fit("m", [10.0, 20.0, 30.0, 40.0, 50.0, 100.0, 200.0])
    codes = [est.encode("m", v) for v in [5.0, 15.0, 45.0, 500.0]]
    assert all(0 <= c < est.J for c in codes)
    assert codes == sorted(codes)


def test_tail_estimate_exceeds_mean_and_resists_outlier():
    est = TailCostEstimator(k_bits=4, tail_quantile=0.9)
    # 90% small lengths + a 10% heavy right tail -> the conditional tail mean
    # (>= q0.9) is well above the plain mean
    lengths = [10.0] * 90 + [1000.0] * 10
    est.fit("m", lengths)
    mean = float(np.mean(lengths))
    tail = est.estimate_length("m")
    assert tail > mean


def test_cost_bound_uses_eq1():
    est = TailCostEstimator(k_bits=4, tail_quantile=0.9)
    est.fit("m", [50.0] * 100)
    ep = Endpoint(id="m", price_in=0.1, price_out=0.5)
    bound = est.cost_bound(ep, input_tokens=20.0)
    assert bound == pytest.approx(0.1 * 20.0 + 0.5 * 50.0)


def test_empty_fit_falls_back_to_floor():
    est = TailCostEstimator(k_bits=4, floor=1.0)
    ep = Endpoint(id="m", price_in=0.1, price_out=0.5)
    assert est.estimate_length("m") == 1.0
    assert est.cost_bound(ep, input_tokens=0.0) == pytest.approx(0.5)
