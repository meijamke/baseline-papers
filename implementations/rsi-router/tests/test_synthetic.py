"""合成数据单测：可复现性、子任务覆盖、成功位一致性、关键词嵌入。"""

from rsi_router.synthetic import (
    CATALOG,
    SKILL_BOOST,
    SUBTASK_NAMES,
    default_knowledge,
    make_default_endpoints,
    make_synthetic_datasets,
    make_synthetic_traces,
)
from rsi_router.models import MODEL_LARGE, MODEL_SMALL


def test_traces_are_reproducible_with_seed():
    a = make_synthetic_traces(8, 4, seed=42)
    b = make_synthetic_traces(8, 4, seed=42)
    assert a == b
    c = make_synthetic_traces(8, 4, seed=43)
    assert a != c


def test_subtask_coverage_is_round_robin():
    traces = make_synthetic_traces(12, 4, seed=0)
    seen = {step.subtask for traj in traces for step in traj.steps}
    assert seen == set(SUBTASK_NAMES)


def test_success_flags_are_monotone_with_skill():
    traces = make_synthetic_traces(12, 4, seed=0)
    for traj in traces:
        for step in traj.steps:
            # 带 skill 的成功位不弱于不带 skill 的成功位。
            assert step.large_with_skill >= step.large_succeeds
            assert step.small_with_skill >= step.small_succeeds


def test_each_step_contains_its_subtask_keyword():
    traces = make_synthetic_traces(12, 4, seed=0)
    for traj in traces:
        for step in traj.steps:
            keywords = CATALOG[step.subtask][0]
            text = step.text.lower()
            # 每个子任务模板至少嵌入两个目录关键词。
            assert sum(k in text for k in keywords) >= 2


def test_default_knowledge_is_all_large_and_empty_skills():
    k = default_knowledge()
    assert {d.name for d in k.subtasks} == set(SUBTASK_NAMES)
    assert k.skills == ()
    for name in SUBTASK_NAMES:
        assert k.strategy.model_for(name) == MODEL_LARGE


def test_default_endpoints_pair():
    eps = make_default_endpoints()
    assert set(eps) == {MODEL_LARGE, MODEL_SMALL}
    assert eps[MODEL_LARGE].model == "DeepSeek-V4.1-Flash"
    assert eps[MODEL_SMALL].model == "Qwen3.5-9B"


def test_datasets_sizes_and_reproducibility():
    mining, validation = make_synthetic_datasets(seed=7, mining_n=12, validation_n=8)
    assert len(mining) == 12
    assert len(validation) == 8
    assert all(len(t.steps) == 4 for t in mining + validation)
    # 独立种子段：两个集合由不同 RNG 流生成。
    mining2, validation2 = make_synthetic_datasets(seed=7, mining_n=12, validation_n=8)
    assert mining == mining2 and validation == validation2