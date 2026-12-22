"""接入层对拍单测：官方 `delegent` 存在时，验证薄封装与契约移植的逐位一致性。

这些测试用 `pytest.importorskip("delegent")` 保护：未安装官方包时跳过（契约级单测
`test_contract.py` 不依赖官方包、始终运行）。官方包可离线安装：
``pip install "delegent @ git+https://github.com/castorini/delegent"``。
"""

import random

import pytest

delegent = pytest.importorskip("delegent")

from delegent_harness import adapter, contract, run_demo  # noqa: E402
from delegent_harness.adapter import (  # noqa: E402
    get_delegent,
    is_available,
    summarize_ledger,
    to_bench_result,
)


def test_official_available_and_api_surface():
    assert is_available()
    d = get_delegent()
    for name in ("agent", "delegate", "ledger", "relay", "slm", "frontier", "corpus", "bm25"):
        assert hasattr(d, name), name
    # 口径相关的关键入口
    assert hasattr(d.ledger, "cost") and hasattr(d.relay, "normalize_usage")


def test_cost_matches_official():
    rng = random.Random(0)
    rows = []
    for _ in range(200):
        role = rng.choice(["frontier", "slm"])
        model = rng.choice(["gpt-6.1-sol", "Qwen3.8-27B-FP8"])
        rows.append({
            "role": role, "model": model, "seconds": round(rng.uniform(0, 300), 3),
            "input_tokens": rng.randint(0, 2_000_000),
            "cached_input_tokens": rng.randint(0, 2_000_000),
            "output_tokens": rng.randint(0, 100_000),
        })
    prices = {"gpt-6.1-sol": (2.0, 0.10, 10.0), "Qwen3.8-27B-FP8": (0.039, 0.039, 1.25)}
    assert contract.cost(rows, prices) == pytest.approx(delegent.ledger.cost(rows, prices))
    assert contract.cost(rows, prices, role="slm") == pytest.approx(
        delegent.ledger.cost(rows, prices, role="slm")
    )


def test_normalize_usage_matches_official():
    anthropic = {"input_tokens": 1000, "cache_read_input_tokens": 800,
                 "cache_creation_input_tokens": 100, "output_tokens": 30}
    assert contract.normalize_usage(anthropic) == delegent.relay.normalize_usage(anthropic)
    openai = {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 900}, "output_tokens": 30}
    assert contract.normalize_usage(openai) == delegent.relay.normalize_usage(openai)
    legacy = {"prompt_tokens": 500, "completion_tokens": 7}
    assert contract.normalize_usage(legacy) == delegent.relay.normalize_usage(legacy)


def test_role_matches_official():
    # launcher：Relay(frontier, slm, frontier_model) 的角色判定
    slm = delegent.slm.SLM("http://x", "slm-x")
    relay_launcher = delegent.relay.Relay(object(), slm, "gpt-x")
    for model in ("gpt-x", "slm-x", "other"):
        assert contract.role(model, frontier_model="gpt-x") == relay_launcher.role(model)
    # attached：Relay(None, slm, None)
    relay_attached = delegent.relay.Relay(None, slm, None)
    for model in ("slm-x", "gpt-x", "other"):
        assert contract.role(model, slm_model="slm-x", attached=True) == relay_attached.role(model)
    relay_launcher.server_close()
    relay_attached.server_close()


def test_to_bench_result_mapping():
    raw = {
        "answer": "Exact Answer: Phobos and Deimos",
        "frontier_calls": 2,
        "frontier_input_tokens": 1000,
        "frontier_cached_tokens": 800,
        "frontier_output_tokens": 40,
        "seconds": 12.3,
        "slm_calls": 2,
        "delegations": [
            {"task": "find the moons", "deliverable": "names", "slm_steps": 2, "finished": True,
             "seconds": 1.0, "slm_input_tokens": 400, "slm_output_tokens": 40},
        ],
        "actions": [
            {"usage": {"input_tokens": 500, "cached_input_tokens": 400, "output_tokens": 20}},
            {"usage": {"input_tokens": 500, "cached_input_tokens": 400, "output_tokens": 20}},
        ],
    }
    bench = to_bench_result(raw, {"gpt-x": (2.0, 0.10, 10.0)}, frontier_model="gpt-x")
    assert bench["answer"] == raw["answer"]
    assert bench["quality_label"] is None  # 质量标签由 bench 侧回填
    assert bench["frontier_calls"] == 2 and bench["slm_calls"] == 2
    assert bench["wall_clock_seconds"] == 12.3
    assert bench["n_delegations"] == 1
    # 成本 = (200 uncached*$2 + 800 cached*$0.10 + 40 output*$10)/1e6 = 0.00088
    assert bench["frontier_cost_usd"] == pytest.approx(0.00088)


def test_summarize_ledger():
    rows = [
        {"role": "frontier", "model": "gpt-x", "seconds": 25.0, "input_tokens": 1_000_000,
         "cached_input_tokens": 800_000, "output_tokens": 500},
        {"role": "slm", "model": "slm-x", "seconds": 30.0, "input_tokens": 4_000_000,
         "cached_input_tokens": 3_500_000, "output_tokens": 20_000},
    ]
    s = summarize_ledger(rows, {"gpt-x": (2.0, 0.10, 10.0)})
    assert s["n_frontier_calls"] == 1 and s["n_slm_calls"] == 1
    assert s["frontier_cost_usd"] == pytest.approx(0.485)
    assert s["frontier_seconds"] == pytest.approx(25.0)
    assert s["slm_seconds"] == pytest.approx(30.0)
    assert s["calls_by_tier"] == {"cloud": 1, "edge": 1}


def test_offline_demo_runs_end_to_end():
    out = run_demo()
    bench = out["bench"]
    assert bench["answer"] == "Exact Answer: Phobos and Deimos"
    assert bench["n_delegations"] == 1 and bench["slm_calls"] == 2
    assert bench["frontier_calls"] == 2
    # 端/云指派：ledger 角色依次为 frontier → slm → frontier
    assert out["ledger_summary"]["roles"] == ["frontier", "slm", "frontier"]
    assert out["ledger_summary"]["tiers"] == ["cloud", "edge", "cloud"]
    assert bench["frontier_cost_usd"] == pytest.approx(0.00088)