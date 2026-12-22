"""推理路由单测：规则式预测器、路由决策、skill 拼接、兜底。"""

from rsi_router.models import MODEL_LARGE, MODEL_SMALL
from rsi_router.router import RuleBasedSubtaskPredictor, route, route_batch
from rsi_router.synthetic import default_knowledge, make_default_endpoints


def test_predictor_picks_correct_subtask():
    k = default_knowledge()
    p = RuleBasedSubtaskPredictor()
    subtask, conf = p.predict(["translate the phrase good morning into Spanish"], k)
    assert subtask == "translation"
    assert 0.0 < conf <= 1.0
    subtask, _ = p.predict(["implement a python function to sort a list"], k)
    assert subtask == "code"


def test_predictor_uses_last_three_steps():
    k = default_knowledge()
    p = RuleBasedSubtaskPredictor()
    history = ["compute the sum of 12 and 18", "retrieve the document about x", "implement a python function to y"]
    subtask, _ = p.predict(history, k)
    assert subtask == "code"  # 最后一步决定子任务


def test_predictor_empty_history_falls_back_with_zero_confidence():
    k = default_knowledge()
    p = RuleBasedSubtaskPredictor()
    subtask, conf = p.predict([], k)
    assert subtask == k.subtasks[0].name
    assert conf == 0.0


def test_route_attaches_skill_and_selects_model():
    k = default_knowledge()
    # 注入一个「translation → small + small skill」的知识包验证 skill 拼接。
    from rsi_router.models import RouterKnowledge, RoutingStrategy, Skill
    k = RouterKnowledge(
        subtasks=k.subtasks,
        rules=k.rules,
        strategy=RoutingStrategy("t", {"translation": MODEL_SMALL}),
        skills=(Skill(subtask="translation", model=MODEL_SMALL, text="translation skill"),),
    )
    d = route(["translate the phrase good morning into Spanish"], k, RuleBasedSubtaskPredictor(), make_default_endpoints())
    assert d.subtask == "translation"
    assert d.model == MODEL_SMALL
    assert d.endpoint.name == "on-device"
    assert d.skill_text == "translation skill"


def test_route_falls_back_to_large_for_unknown_subtask():
    k = default_knowledge()
    d = route(["some totally unclassifiable text"], k, RuleBasedSubtaskPredictor(), make_default_endpoints())
    # 无规则命中 → 回落到第一个子任务；默认策略全 large。
    assert d.model == MODEL_LARGE


def test_route_batch():
    k = default_knowledge()
    ds = route_batch(
        [["translate the phrase good morning into Spanish"], ["compute the sum of 1 and 2"]],
        k,
        RuleBasedSubtaskPredictor(),
        make_default_endpoints(),
    )
    assert [d.subtask for d in ds] == ["translation", "arithmetic"]


def test_route_accepts_bare_string_as_single_step():
    k = default_knowledge()
    d = route("compute the sum of 1 and 2", k, RuleBasedSubtaskPredictor(), make_default_endpoints())
    assert d.subtask == "arithmetic"