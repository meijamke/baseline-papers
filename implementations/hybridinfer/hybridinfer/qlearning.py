"""离线表格 Q-learning：在固定转移集上做多轮批量更新，产出 15×3 Q 表与贪心策略。

Q 表为纯 Python 二维列表 `Q[state][action]`（15×3，无第三方依赖）。离线学习只遍历
给定转移集，不与环境交互；数据不足的状态保持初值（贪心时靠 tie-break 兜底）。
"""

from __future__ import annotations

from typing import Sequence

from .models import N_ACTIONS, QLearningParams, Transition
from .state import N_STATES


def zero_q(init: float = 0.0) -> list[list[float]]:
    """新建 15×3 全 0（或初值）Q 表。"""
    return [[init] * N_ACTIONS for _ in range(N_STATES)]


def learn_offline_q(
    transitions: Sequence[Transition],
    params: QLearningParams | None = None,
) -> list[list[float]]:
    """离线批量 Q-learning。

    对固定转移集整体重复 `n_sweeps` 轮，每轮对每条 (s,a,r,s') 做标准 Q 更新：

        Q[s][a] += alpha · (r + gamma·max_a' Q[s'][a'] − Q[s][a])

    确定性、无随机性（超参确定即结果确定）。
    """
    params = params or QLearningParams()
    q = zero_q(params.init_q)
    for _ in range(params.n_sweeps):
        for tr in transitions:
            target = tr.reward + params.gamma * max(q[tr.next_state])
            q[tr.state][tr.action] += params.alpha * (target - q[tr.state][tr.action])
    return q


def greedy_policy(q: Sequence[Sequence[float]]) -> list[int]:
    """Q 表 → 每个状态 argmax 动作（tie 时取最小下标，确定性）。"""
    policy: list[int] = []
    for row in q:
        best = 0
        best_v = row[0]
        for a in range(1, N_ACTIONS):
            if row[a] > best_v:
                best, best_v = a, row[a]
        policy.append(best)
    return policy
