"""端到端离线 demo：合成转移 → 表格 Q-learning → 策略表 + b_local 消融。

复现论文核心洞见：*无 b_local 时最优策略退化为全 offload*，locality bonus 是热感知
路由有意义的必要条件。demo 固定种子，输出完全确定。
"""

from __future__ import annotations

from dataclasses import replace

from .models import Observation, Tier
from .qlearning import greedy_policy, learn_offline_q
from .router import HybridInferRouter
from .signals import RewardConfig, default_reward, default_signals, default_thermal
from .state import COMPLEXITY_LABELS, HEADROOM_LABELS, N_COMPLEXITY_BINS
from .synthetic import N_TRANSITIONS, make_synthetic_transitions

_TIER_SHORT = {Tier.ON_DEVICE: "on-dev", Tier.EDGE: "edge", Tier.CLOUD: "cloud"}


def _print_policy(policy: list[Tier]) -> None:
    width = max(len(COMPLEXITY_LABELS[0]), len("headroom")) + 2
    header = "".join(f"{lbl:>{width}}" for lbl in COMPLEXITY_LABELS)
    print(f"{'':>{width}}{header}")
    for h in range(5):
        cells = "".join(
            f"{_TIER_SHORT[policy[h * N_COMPLEXITY_BINS + c]]:>{width}}" for c in range(3)
        )
        print(f"{HEADROOM_LABELS[h]:>{width}}{cells}")


def run_demo(seed: int = 0) -> None:
    print(f"合成 {N_TRANSITIONS} 条转移（seed={seed}）→ 离线表格 Q-learning（15×3）")
    transitions = make_synthetic_transitions(seed=seed)
    q = learn_offline_q(transitions)
    router = HybridInferRouter(q)

    print("\n学习到的策略（行=热裕量 h0..h4，列=复杂度 simple/medium/complex）：")
    _print_policy(router.policy())

    print("\n核心洞见消融（b_local）：")
    q_no_bonus = learn_offline_q(
        make_synthetic_transitions(seed=seed, cfg=replace(default_reward, b_local=0.0))
    )
    policy_no_bonus = HybridInferRouter(q_no_bonus).policy()
    policy_with = router.policy()
    ondev_no = policy_no_bonus.count(Tier.ON_DEVICE)
    ondev_with = policy_with.count(Tier.ON_DEVICE)
    print(f"  b_local=0   → 选 on-device 的状态数：{ondev_no:>2}（全 offload）")
    print(f"  b_local>0   → 选 on-device 的状态数：{ondev_with:>2}")

    print("\n样例路由（可注入观测 → tier）：")
    examples = [
        ("简单·高裕量", Observation(word_count=12, multi_step=False, thermal_headroom=4)),
        ("简单·低裕量", Observation(word_count=12, multi_step=False, thermal_headroom=0)),
        ("中等·高裕量", Observation(word_count=45, multi_step=False, thermal_headroom=4)),
        ("复杂多步·高裕量", Observation(word_count=60, multi_step=True, thermal_headroom=4)),
    ]
    for name, obs in examples:
        d = router.route(obs)
        print(
            f"  {name:<14} -> {d.tier.value:<10}"
            f"  quality={d.signals.quality:.2f}"
            f"  latency={d.signals.latency_ms:.0f}ms"
            f"  ttft={d.signals.ttft_ms:.0f}ms"
            f"  cost={d.signals.cost_usd:.4f}usd"
        )

    print("\n复现完成：https://github.com/meijamke/baseline-papers/issues/73")


def main() -> None:
    run_demo()


if __name__ == "__main__":
    main()