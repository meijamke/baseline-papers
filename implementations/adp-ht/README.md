# ADP-HT — Pathwise-Budgeted LLM Routing（arXiv 2611.05835）参考实现

> 预算/在线 bandit 范式代表：固定预算 `B` 下，在线为每个任务在候选模型池里选一个端点（可选重试），目标是最大化**停机前解决的任务数**（Eq.3）。纯 Python、离线可跑、不依赖网络/真机/付费 API；自带 pytest 单测。

## 算法结构（对应 notes 的式子编号）

| 组件 | 作用 | 式子 | 本文实现 |
|---|---|---|---|
| 成本模型 | 每次调用成本 = `ρ_in·ℓ_in + ρ_out·ℓ_out`（纯货币 $/token） | Eq.1 | `Endpoint.cost()` |
| 路径账本 / 停机 | 累计扣费 `C_s = Σ G_u c_u`，越界即停服 `τ_B` | Eq.2 | `ADPHTRouter.ledger` / `select(stop)` |
| 目标 | 最大化停机前解决的不同任务数 | Eq.3 | `run_episode()["solved"]` |
| 混合奖励学习器 | 共享任务难度 + 端点专属调整 + UCB → solve 概率 | Eq.5/6 | `HybridRewardModel` |
| K-bit 分位数尾成本 | `J=2^K` 区间分位数网格 → 响应长度尾部 → 单侧 pre-call 成本上界 | Eq.8–11 | `TailCostEstimator` |
| shadow price | 双速（fast=最近收费 / slow=pacing 乘子）按剩余预算调成本惩罚 | — | `ShadowPrice` |
| retry gate | 决定失败任务是否继续占预算（及用哪个端点重试） | — | `RetryGate` |

每步的选点分数为 `score(a) = UCB solve概率(a) − shadow_price × (pre-call成本上界(a) / 预算 B)`（成本按预算比例归一化，保证与 `[0,1]` 的概率同量纲），取 argmax（或当预算连最便宜端点都付不起时停服、当最高分 ≤ 0 时拒绝该任务但不停服）。`select` 同时返回按分数降序的完整 `ranking`（即「选中的端点（或排序）」）。

## 安装与测试

依赖仅 `numpy`（离线）。在 `implementations/adp-ht/` 下：

```bash
python -m pytest
```

覆盖：K-bit 分位数估计、剩余预算惩罚（shadow price）、retry gate、固定种子复现同一分配轨迹。

## 用法

```python
from adp_ht import ADPHTRouter, make_endpoints, make_history, make_observations, make_outcome_fn

endpoints = make_endpoints()                 # small / medium / large 三档定价
router = ADPHTRouter(budget=500.0, seed=0)
router.fit(make_history(endpoints, n_tasks=500, seed=11))   # 离线拟合（回放轨迹）

obs = make_observations(60, seed=5)
summary = router.run_episode(obs, endpoints, make_outcome_fn(seed=9))
print(summary)                                # calls/retries/solved/ledger/stopped
```

更细粒度的接口：`select(observation, endpoints) -> RouteDecision`、`observe(observation, endpoint, output_tokens, solved)`、`should_retry(observation, endpoints)`。真实/评测环境下把 `make_outcome_fn` 换成从 DeviceRouterBench 读取的真实 outcome 回调即可；`select` 输出可直接喂给 bench 的端点调度层。

## Fidelity 边界（诚实标注，不得伪造）

1. **论文式子原文未离线取到**：本 worker 环境仅放行 GitHub 网络，`arxiv.org` 不可达，未能逐字取回 Eq.5/6/8–11 的精确函数形式。上面「本文实现」列的每个组件，其**结构**（共享难度+端点调整+UCB 的混合奖励、`2^K` 分位数网格+尾部条件均值、双速 shadow price、预算感知 retry gate）严格按 `notes/2611.05835-ADP-HT.md` 与 `SELECTION.md` 的描述复现，但**具体数值/学习率/截断等是标准做法下的自选超参**，不是论文原式。若有精确式子来源，应回填替换。
2. **延迟**：论文全文 latency 零命中、完全缺失（`notes` 已判明），故本实现**不建模延迟**，也不臆造延迟轴。
3. **成本口径**：纯货币 `$/token`（Eq.1），不含延迟/时间成分（与 `成本延迟口径辨析.md` 一致）。
4. **输入信号无降级**：ADP-HT 所需输入为「任务难度特征 + 每步 token 成本 + solve 标签」，均为 DeviceRouterBench 可直接提供的可观测信号，**不涉及 hidden states / logprob / GPU**，因此无需降级伪造；但本实现仍提供「可注入接口 + 合成测试数据」用于离线单测与演示。
5. **合成数据仅用于测试**：`synthetic.py` 生成的是合成任务/轨迹/outcome，用于离线拟合与单测，不代表任何真实 benchmark 分布，不得当作论文评测结果。

## 复现性

策略本身（UCB、shadow price、分位数网格、retry gate）是确定性的；`run_episode` 的随机性全部来自注入的 `outcome_fn`（`make_outcome_fn(seed=…)`）。同一 seed + 同一输入流 → 同一分配轨迹（见 `tests/test_router.py::test_seed_reproduces_allocation_trajectory`）。
