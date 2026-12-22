"""契约单测：数据模型、识别规则打分、token 计数、兜底行为。"""

from rsi_router import models
from rsi_router.models import (
    DEFAULT_SUBTASK,
    HISTORY_STEPS,
    LARGE_MODEL_ID,
    MODEL_LARGE,
    MODEL_SMALL,
    SMALL_MODEL_ID,
    Endpoint,
    IdentificationRule,
    RoutingStrategy,
    Skill,
    TraceStep,
    count_tokens,
    tokenize,
)


def test_model_ids_are_paper_fixed_pair():
    assert LARGE_MODEL_ID == "DeepSeek-V4.1-Flash"
    assert SMALL_MODEL_ID == "Qwen3.5-9B"
    assert HISTORY_STEPS == 3


def test_tokenize_lowercases_and_splits():
    assert tokenize("Compute the SUM of 12 and 34!") == (
        "compute",
        "the",
        "sum",
        "of",
        "12",
        "and",
        "34",
    )
    assert count_tokens("a b c") == 3
    assert count_tokens("") == 0


def test_identification_rule_scores_keyword_hits():
    rule = IdentificationRule(subtask="arithmetic", keywords=("compute", "sum"))
    assert rule.score("please compute the sum compute") == 3.0
    assert rule.score("translate this phrase") == 0.0


def test_routing_strategy_falls_back_to_large():
    strategy = RoutingStrategy("x", {"arithmetic": MODEL_SMALL})
    assert strategy.model_for("arithmetic") == MODEL_SMALL
    assert strategy.model_for("unknown") == MODEL_LARGE


def test_step_succeeds_applies_skill():
    step = TraceStep(
        text="x",
        subtask="code",
        large_succeeds=False,
        small_succeeds=False,
        large_with_skill=True,
        small_with_skill=True,
        input_tokens=1,
        output_tokens=1,
    )
    skill = Skill(subtask="code", model=MODEL_LARGE, text="s")
    assert step.succeeds(MODEL_LARGE, None) is False
    assert step.succeeds(MODEL_LARGE, skill) is True
    assert step.succeeds(MODEL_SMALL, None) is False


def test_router_knowledge_skill_lookup():
    knowledge = models.RouterKnowledge(
        skills=(
            Skill(subtask="code", model=MODEL_SMALL, text="s"),
            Skill(subtask="code", model=MODEL_LARGE, text="l"),
        )
    )
    assert knowledge.skill_for("code", MODEL_SMALL).text == "s"
    assert knowledge.skill_for("code", MODEL_LARGE).text == "l"
    assert knowledge.skill_for("translation", MODEL_SMALL) is None


def test_default_subtask_constants():
    assert DEFAULT_SUBTASK == "general"
    assert Endpoint("cloud", LARGE_MODEL_ID, MODEL_LARGE).tier == MODEL_LARGE