"""接入层对拍单测：官方 `prorouter` 存在时，验证薄封装与契约移植的逐位一致性。

这些测试用 `pytest.importorskip("prorouter")` 保护：未安装官方包时跳过（契约级
单测 `test_contract.py` 不依赖官方包、始终运行）。官方包可离线安装：
``pip install "prorouter @ git+https://github.com/xinyuangui2/pro-router"``。
"""

import math

import numpy as np
import pytest

prorouter = pytest.importorskip("prorouter", exc_type=ImportError)

from pro_router import adapter, contract, run_demo  # noqa: E402
from pro_router.adapter import get_prorouter, is_available, route, to_bench_result  # noqa: E402


def _random_traces(rng, n=12):
    chosen, top = [], []
    for _ in range(n):
        p = rng.uniform(0.3, 0.99)
        rest = [(1 - p) * 0.5 ** (i + 1) for i in range(19)]
        probs = [p] + rest
        chosen.append(math.log(p))
        top.append([math.log(q) for q in probs])
    return chosen, top


def test_official_available_and_shim():
    assert is_available()
    pr = get_prorouter()
    for name in ("Verifier", "Router", "Endpoint", "RouteResult", "features", "calibrate"):
        assert hasattr(pr, name), name


def test_features_match_official():
    rng = np.random.default_rng(42)
    for _ in range(20):
        chosen, top = _random_traces(rng, n=rng.integers(1, 15))
        mine = contract.from_token_logprobs(chosen, top)
        official = prorouter.features.from_token_logprobs(chosen, top)
        np.testing.assert_allclose(mine, official, rtol=1e-6, atol=1e-6)


def test_openai_features_match_official():
    resp = {
        "choices": [
            {
                "logprobs": {
                    "content": [
                        {
                            "logprob": -0.4,
                            "top_logprobs": [
                                {"logprob": -0.4},
                                {"logprob": -1.1},
                                {"logprob": -2.2},
                            ],
                        },
                        {
                            "logprob": -0.9,
                            "top_logprobs": [
                                {"logprob": -0.9},
                                {"logprob": -1.3},
                                {"logprob": -2.0},
                            ],
                        },
                    ]
                }
            }
        ]
    }
    np.testing.assert_allclose(
        contract.from_openai(resp), prorouter.features.from_openai(resp), rtol=1e-6
    )


def test_calibrate_match_official():
    rng = np.random.default_rng(7)
    scores = rng.uniform(0, 1, 200)
    labels = rng.integers(0, 2, 200)
    np.testing.assert_allclose(
        contract.threshold_for_ship_rate(scores, 0.6),
        prorouter.calibrate.threshold_for_ship_rate(scores, 0.6),
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        contract.threshold_for_accuracy(scores, labels, 0.9),
        prorouter.calibrate.threshold_for_accuracy(scores, labels, 0.9),
        rtol=1e-9,
    )
    assert contract.auroc(scores, labels) == pytest.approx(
        prorouter.calibrate.auroc(scores, labels)
    )


def test_verifier_contract():
    v = prorouter.Verifier.from_pretrained()
    assert v.n_parameters == 67_329  # 官方 README 报告的参数量
    # 空答案 → 0 分（强制 escalate）
    assert v.score([]) == 0.0
    # 合成响应 → 分数落在 [0,1]
    rng = np.random.default_rng(3)
    chosen, top = _random_traces(rng, n=8)
    score = v.score(contract.from_token_logprobs(chosen, top))
    assert 0.0 <= score <= 1.0


def test_demo_flow_reproduces_official():
    out = run_demo()
    results = out["results"]
    assert len(results) == 8
    tiers = {r.tier for r in results}
    assert tiers <= {"small", "large"}
    assert all(0.0 <= r.score <= 1.0 for r in results)
    # 官方 demo 结果：5 ship / 3 escalate，ship rate 62%
    assert out["stats"]["shipped"] == 5
    assert out["stats"]["escalated"] == 3
    assert out["ship_rate"] == pytest.approx(5 / 8)


def test_route_convenience_and_bench_mapping():
    pr = get_prorouter()

    def small(messages, **params):
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Paris"},
                    "logprobs": {
                        "content": [
                            {
                                "logprob": -0.05,
                                "top_logprobs": [
                                    {"logprob": -0.05},
                                    {"logprob": -1.5},
                                    {"logprob": -2.0},
                                ],
                            }
                        ]
                    },
                }
            ]
        }

    def large(messages, **params):
        return {"choices": [{"message": {"role": "assistant", "content": "Paris"}}]}

    r = route([{"role": "user", "content": "capital of France?"}], small=small, large=large)
    assert r.tier in ("small", "large")
    assert 0.0 <= r.score <= 1.0

    bench = to_bench_result(r)
    assert bench["selected_endpoint"] == r.tier
    assert bench["tier"] == r.tier
    assert bench["score"] == r.score
    assert "small_latency_s" in bench and "large_latency_s" in bench