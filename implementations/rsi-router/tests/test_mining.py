"""Stage ① Subtask Mining 单测：判别性关键词、定义/规则覆盖、幂等。"""

from rsi_router.mining import RuleBasedSubtaskMiner
from rsi_router.models import tokenize
from rsi_router.synthetic import SUBTASK_NAMES, make_synthetic_traces


def test_miner_recovers_all_subtasks():
    traces = make_synthetic_traces(12, 4, seed=0)
    defs, rules = RuleBasedSubtaskMiner().mine(traces)
    assert {d.name for d in defs} == set(SUBTASK_NAMES)
    assert {r.subtask for r in rules} == set(SUBTASK_NAMES)


def test_miner_rules_are_discriminative():
    traces = make_synthetic_traces(12, 4, seed=0)
    defs, rules = RuleBasedSubtaskMiner().mine(traces)
    rule_by = {r.subtask: r for r in rules}
    # 每个子任务自己的规则在自己的文本上得分，且在其关键词上至少命中一次。
    for traj in traces:
        for step in traj.steps:
            rule = rule_by[step.subtask]
            assert rule.score(step.text) >= 1.0


def test_mined_keywords_are_subset_of_text_tokens():
    traces = make_synthetic_traces(12, 4, seed=0)
    _, rules = RuleBasedSubtaskMiner().mine(traces)
    all_tokens = {tok for traj in traces for s in traj.steps for tok in tokenize(s.text)}
    for rule in rules:
        for kw in rule.keywords:
            assert kw in all_tokens


def test_miner_is_idempotent():
    traces = make_synthetic_traces(12, 4, seed=0)
    miner = RuleBasedSubtaskMiner()
    assert miner.mine(traces) == miner.mine(traces)


def test_miner_empty_traces():
    defs, rules = RuleBasedSubtaskMiner().mine([])
    assert defs == () and rules == ()