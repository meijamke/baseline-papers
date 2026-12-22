"""Q-learning 单测：表形状、更新公式、收敛、确定性。"""

import pytest

from hybridinfer import (
    QLearningParams,
    Transition,
    greedy_policy,
    learn_offline_q,
    zero_q,
)


def test_zero_q_shape():
    q = zero_q()
    assert len(q) == 15
    assert all(len(row) == 3 for row in q)
    assert all(v == 0.0 for row in q for v in row)


def test_single_transition_alpha_one_gamma_zero():
    # 一条转移、alpha=1、gamma=0 → 一回合后 Q[s][a] = r
    tr = Transition(state=0, action=2, reward=0.75, next_state=1)
    q = learn_offline_q([tr], QLearningParams(alpha=1.0, gamma=0.0, n_sweeps=1))
    assert q[0][2] == pytest.approx(0.75)
    assert q[0][0] == 0.0 and q[0][1] == 0.0


def test_converges_toward_reward_with_gamma_zero():
    # gamma=0 时反复扫同一转移应收敛到 r（无自举项）
    tr = Transition(state=3, action=1, reward=1.0, next_state=3)
    q = learn_offline_q([tr], QLearningParams(alpha=0.1, gamma=0.0, n_sweeps=200))
    assert q[3][1] == pytest.approx(1.0, abs=1e-3)


def test_gamma_bootstraps_next_state_value():
    # r=0, gamma=1：目标值完全来自下一状态的最大 Q
    transitions = [
        Transition(state=0, action=1, reward=0.0, next_state=2),
        Transition(state=2, action=0, reward=1.0, next_state=2),
    ]
    q = learn_offline_q(transitions, QLearningParams(alpha=1.0, gamma=1.0, n_sweeps=1))
    # 一轮扫完，Q[2][0]=1；Q[0][1] 的目标取决于扫描顺序，但下一状态 Q 一旦到位即可传播
    q = learn_offline_q(transitions, QLearningParams(alpha=0.5, gamma=1.0, n_sweeps=200))
    assert q[0][1] > 0.5  # 通过自举学会后续状态的价值


def test_greedy_policy_picks_argmax():
    q = zero_q()
    q[0][1] = 5.0
    q[0][2] = 3.0
    policy = greedy_policy(q)
    assert policy[0] == 1
    assert len(policy) == 15


def test_deterministic():
    from hybridinfer import make_synthetic_transitions

    trs = make_synthetic_transitions(seed=7)
    q1 = learn_offline_q(trs)
    q2 = learn_offline_q(make_synthetic_transitions(seed=7))
    assert q1 == q2