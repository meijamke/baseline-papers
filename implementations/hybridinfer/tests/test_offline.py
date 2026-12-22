"""端到端离线 demo 单测：三层策略都有覆盖、b_local 消融、确定性。"""

from dataclasses import replace

from hybridinfer import (
    HybridInferRouter,
    Observation,
    Tier,
    learn_offline_q,
    make_synthetic_transitions,
    default_reward,
)
from hybridinfer.state import N_COMPLEXITY_BINS


def _default_router():
    q = learn_offline_q(make_synthetic_transitions(seed=0))
    return HybridInferRouter(q)


def _router_with_no_locality_bonus():
    cfg = replace(default_reward, b_local=0.0)
    q = learn_offline_q(make_synthetic_transitions(seed=0, cfg=cfg))
    return HybridInferRouter(q)


def test_all_three_tiers_are_used():
    policy = _default_router().policy()
    assert Tier.ON_DEVICE in policy
    assert Tier.EDGE in policy
    assert Tier.CLOUD in policy


def test_complex_queries_route_to_cloud():
    policy = _default_router().policy()
    # 复杂度箱 2 的状态下标 = 2, 5, 8, 11, 14（每个热裕量档的最后一列）
    for h in range(5):
        assert policy[h * N_COMPLEXITY_BINS + 2] is Tier.CLOUD


def test_thermal_awareness_on_device_needs_headroom():
    router = _default_router()
    # 简单查询：高裕量 on-device，低裕量 offload
    high = router.route(Observation(word_count=12, multi_step=False, thermal_headroom=4))
    low = router.route(Observation(word_count=12, multi_step=False, thermal_headroom=0))
    assert high.tier is Tier.ON_DEVICE
    assert low.tier is not Tier.ON_DEVICE


def test_locality_bonus_is_necessary_for_on_device():
    # 论文核心洞见：无 b_local 时最优策略退化为全 offload
    policy_no = _router_with_no_locality_bonus().policy()
    assert Tier.ON_DEVICE not in policy_no
    assert Tier.ON_DEVICE in _default_router().policy()


def test_demo_is_deterministic():
    q1 = learn_offline_q(make_synthetic_transitions(seed=0))
    q2 = learn_offline_q(make_synthetic_transitions(seed=0))
    assert q1 == q2
    assert HybridInferRouter(q1).policy() == HybridInferRouter(q2).policy()


def test_run_demo_executes():
    import hybridinfer.offline as offline

    # 确保 demo 主流程可无异常跑完（输出到 stdout 不捕获）
    offline.run_demo(seed=0)