"""成本模型单测：1:30 参考比、成本公式、路由与 skill 上下文计入、单调性。"""

import pytest

from rsi_router.cost import (
    DEFAULT_LARGE_INPUT_USD_PER_1M,
    DEFAULT_LARGE_OUTPUT_USD_PER_1M,
    ROUTING_OUTPUT_TOKENS,
    SMALL_RATIO,
    Pricing,
    default_pricing,
    route_cost_usd,
)
from rsi_router.models import MODEL_LARGE, MODEL_SMALL, Skill, TraceStep


def test_small_model_is_one_thirtieth():
    p = default_pricing()
    assert SMALL_RATIO == pytest.approx(1.0 / 30.0)
    assert p.input_usd(MODEL_SMALL) == pytest.approx(p.input_usd(MODEL_LARGE) / 30.0)
    assert p.output_usd(MODEL_SMALL) == pytest.approx(p.output_usd(MODEL_LARGE) / 30.0)


def test_cost_of_call_formula():
    p = Pricing(large_input_usd_per_1m=1.0, large_output_usd_per_1m=2.0)
    # 1M input + 1M output on large = 1 + 2 = 3 USD.
    assert p.cost_of_call(MODEL_LARGE, 1_000_000, 1_000_000) == pytest.approx(3.0)
    # small = 3.0 / 30.
    assert p.cost_of_call(MODEL_SMALL, 1_000_000, 1_000_000) == pytest.approx(0.1)


def _step(**kw):
    defaults = dict(
        text="compute the sum",
        subtask="arithmetic",
        large_succeeds=True,
        small_succeeds=False,
        large_with_skill=True,
        small_with_skill=True,
        input_tokens=10,
        output_tokens=5,
    )
    defaults.update(kw)
    return TraceStep(**defaults)


def test_route_cost_includes_skill_context_tokens():
    p = default_pricing()
    step = _step()
    skill = Skill(subtask="arithmetic", model=MODEL_LARGE, text="re-check the hardest")
    no_skill = route_cost_usd(p, MODEL_LARGE, step, None, routing_input_tokens=3)
    with_skill = route_cost_usd(p, MODEL_LARGE, step, skill, routing_input_tokens=3)
    # skill 上下文 token 计入输入，成本严格更高。
    assert with_skill > no_skill


def test_route_cost_includes_routing_call():
    p = default_pricing()
    step = _step()
    base = p.cost_of_call(MODEL_LARGE, step.input_tokens, step.output_tokens)
    total = route_cost_usd(p, MODEL_LARGE, step, None, routing_input_tokens=3)
    # 总成本 = 执行成本 + 路由调用（小模型 3 输入 + 固定输出 token）。
    routing = p.cost_of_call(MODEL_SMALL, 3, ROUTING_OUTPUT_TOKENS)
    assert total == pytest.approx(base + routing)


def test_large_is_more_expensive_than_small_same_tokens():
    p = default_pricing()
    step = _step()
    large_cost = route_cost_usd(p, MODEL_LARGE, step, None, routing_input_tokens=3)
    small_cost = route_cost_usd(p, MODEL_SMALL, step, None, routing_input_tokens=3)
    assert large_cost > small_cost


def test_cost_is_monotone_in_tokens():
    p = default_pricing()
    a = p.cost_of_call(MODEL_LARGE, 10, 5)
    b = p.cost_of_call(MODEL_LARGE, 11, 5)
    assert b > a