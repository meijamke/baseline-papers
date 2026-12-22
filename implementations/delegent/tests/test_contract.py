"""契约单测：成本公式 + 角色指派 + usage 归一化（离线、无 GPU、无官方依赖，确定性）。"""

import pytest

from delegent_harness import contract
from delegent_harness.contract import (
    DEFAULT_PRICES,
    ROLE_FRONTIER,
    ROLE_SLM,
    TIER_CLOUD,
    TIER_EDGE,
    cost,
    frontier_cost,
    normalize_usage,
    role,
    slm_cost,
    tier_for_role,
)


def _row(role, model, input_tokens, cached, output, seconds=0.0):
    return {"role": role, "model": model, "seconds": seconds,
            "input_tokens": input_tokens, "cached_input_tokens": cached, "output_tokens": output}


def test_default_prices_match_paper_formula():
    # 论文 §3 Cost：$2 / $0.10 / $10 per M token（uncached / cached / output）
    assert DEFAULT_PRICES["gpt-6.1-sol"] == (2.0, 0.10, 10.0)


def test_cost_paper_formula():
    # 200k uncached + 800k cached + 500 output → (200000*2 + 800000*0.1 + 500*10)/1e6 = 0.485
    rows = [_row("frontier", "gpt-6.1-sol", 1_000_000, 800_000, 500)]
    assert cost(rows) == pytest.approx(0.485)
    assert frontier_cost(rows) == pytest.approx(0.485)


def test_cost_filters_by_role():
    rows = [
        _row("frontier", "gpt-x", 1_000_000, 0, 0),   # $2
        _row("slm", "slm-x", 1_000_000, 0, 0),        # 不计入 frontier 成本
    ]
    assert frontier_cost(rows, {"gpt-x": (2.0, 0.10, 10.0)}) == pytest.approx(2.0)
    assert slm_cost(rows, {"slm-x": (2.0, 0.10, 10.0)}) == pytest.approx(2.0)


def test_cost_uncached_is_input_minus_cached():
    rows = [_row("frontier", "gpt-x", 1_000_000, 600_000, 0)]
    # 400k uncached * $2 + 600k cached * $0.10 = $0.86
    assert frontier_cost(rows, {"gpt-x": (2.0, 0.10, 10.0)}) == pytest.approx(0.86)


def test_cost_missing_price_raises():
    with pytest.raises(KeyError):
        cost([_row("frontier", "unknown-model", 1, 0, 0)])


def test_cost_price_override_and_empty():
    assert cost([], {"gpt-x": (2.0, 0.10, 10.0)}) == 0.0
    rows = [_row("frontier", "gpt-x", 1_000_000, 0, 0)]
    assert cost(rows, {"gpt-x": (1.0, 1.0, 1.0)}) == pytest.approx(1.0)


def test_normalize_usage_anthropic():
    usage = {"input_tokens": 1000, "cache_read_input_tokens": 800, "cache_creation_input_tokens": 100,
             "output_tokens": 30}
    out = normalize_usage(usage)
    assert out == {"input_tokens": 1900, "cached_input_tokens": 800, "cache_write_tokens": 100,
                   "output_tokens": 30}


def test_normalize_usage_openai():
    usage = {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 900}, "output_tokens": 30}
    out = normalize_usage(usage)
    assert out == {"input_tokens": 1000, "cached_input_tokens": 900, "output_tokens": 30}


def test_normalize_usage_openai_legacy_prompt_tokens():
    usage = {"prompt_tokens": 500, "completion_tokens": 7}
    out = normalize_usage(usage)
    assert out == {"input_tokens": 500, "cached_input_tokens": None, "output_tokens": 7}


def test_role_launcher_routes_by_model_name():
    # 主循环命名 frontier 模型 → 云；其余一切 → 端
    assert role("gpt-6.1-sol", frontier_model="gpt-6.1-sol") == ROLE_FRONTIER
    assert role("Qwen3.8-27B-FP8", frontier_model="gpt-6.1-sol") == ROLE_SLM
    assert role("anything-else", frontier_model="gpt-6.1-sol") == ROLE_SLM


def test_role_attached_routes_only_slm():
    # attached：代理自选 frontier 模型，只有命名 SLM 的调用归端，其余透传为云
    assert role("slm-x", slm_model="slm-x", attached=True) == ROLE_SLM
    assert role("gpt-6.1-sol", slm_model="slm-x", attached=True) == ROLE_FRONTIER


def test_tier_mapping():
    assert tier_for_role(ROLE_FRONTIER) == TIER_CLOUD
    assert tier_for_role(ROLE_SLM) == TIER_EDGE


def test_cost_contains_no_latency_component():
    # 成本只看 token 数，seconds 字段即使存在也不进入成本（延迟独立报告）
    a = [_row("frontier", "gpt-x", 1_000_000, 0, 0, seconds=0.0)]
    b = [_row("frontier", "gpt-x", 1_000_000, 0, 0, seconds=999.0)]
    assert frontier_cost(a, {"gpt-x": (2.0, 0.10, 10.0)}) == frontier_cost(b, {"gpt-x": (2.0, 0.10, 10.0)})


def test_contract_roles_and_tiers_constant():
    assert contract.ROLES == (ROLE_FRONTIER, ROLE_SLM)
    assert {TIER_CLOUD, TIER_EDGE} == {"cloud", "edge"}