# RouteWeaver (arXiv 2610.19705) — pure-Python reference implementation

> 纯 Python、离线可跑的参考实现：单策略 π_θ 先选执行模式
> `m ∈ {single, multi, agentic}`，再在模式内逐 step 路由冻结 Worker。
> 本目录只实现「路由决策结构 + COMET-GRPO 训练算法结构」的**参考形态**，
> **不是**训练好的 Qwen3-4B 路由策略，**不**复现论文的数字。

## 一句话说明

对应 issue #47：输入「观测（query/历史）+ 候选 endpoint 列表」，输出「模式 + 每步选中的
endpoint（+ 子查询 / role / 依赖）」。固定随机种子可复现同一路由决策，自带 pytest 单测。

## 与新论文口径的对应（来自 notes + SELECTION.md，未改动）

| 论文要素 | 本实现位置 |
|---|---|
| 决策单元：per-step 先选模式再逐 step 选 Worker | `policy.py` / `structure.py` |
| 6 个冻结 Worker，只按匿名 id + 能力描述暴露 | `workers.py`（转抄官方 `worker_alias.py`） |
| 成本 `C(τ)` = Σ worker token × Table 7 固定参考价 $，**排除 router** | `cost.py` |
| `S_cost = 1 / (1 + C / C_ref)`，`C_ref = 0.0070716653` | `cost.py` / `reward.py` |
| 质量 `r_task ∈ {1,0,-1}`；成本混入权重 α | `reward.py` |
| 统一动作文法 `<mode>`/`<route>`/`<paradigm>`/`<layer>` | `grammar.py` |
| COMET-GRPO：mode 级 `A_mode` 与模式内 `A_inner` 解耦 advantage | `comet_grpo.py` |
| PPO clipped + KL + minimum-support + progressive exploration | `comet_grpo.py` |
| 延迟：论文未定义（latency 零出现），本实现**不建模** | — |

## 目录结构

```
routeweaver/           包
  types.py             观测 / 端点 / 路由动作 / 决策 / 轨迹 数据结构
  workers.py           6 冻结 Worker + Table 7 价格 + C_ref（转抄官方仓库）
  grammar.py           统一 trajectory 文法的序列化 / 解析 / 校验
  structure.py         模式 → 每步形状（步数 / 子查询 / role / refs）
  cost.py              单次 / 轨迹成本 + S_cost
  reward.py            r_task + α·S_cost
  features.py          合成关键词特征（hidden states 的离线替身）
  policy.py            RouterPolicy 接口 + ReferenceRouterPolicy + ParametricPolicy
  comet_grpo.py        A_mode/A_inner 解耦 advantage + PPO/KL/support + 离线拟合器
  data.py              合成观测 / 任务奖励 / 成本（确定性）
tests/                 pytest 单测
```

## 运行

```bash
cd implementations/routeweaver
python -m pytest -q          # 33 项，覆盖模式分支 / step 选中 / 种子复现 / 文法 / 成本 / advantage 恒等式
```

离线网关示例：

```python
from routeweaver import ReferenceRouterPolicy, WORKER_POOL, Observation
d = ReferenceRouterPolicy().route(Observation("What is the capital of France?"), WORKER_POOL, None)
print(d.mode, [s.model for s in d.steps])   # single, ['worker_...']
```

## fidelity 边界（诚实声明，未伪造）

**忠实复现（结构级）**

* 统一动作文法与校验规则（模式、paradigm、layer、route 的 id/model/role/refs、agentic ≤8 次调用、
  single=1 次、multi=2–4 次）与官方 `route_grammar.py` 的语义一致。
* 6 个 Worker 的匿名 id + 能力描述、Table 7 固定参考价、`C_ref=0.0070716653` 均**逐字转抄**
  官方仓库（`routing/worker_alias.py`、`rewards/cost_model.py`、`configs/cost_ref.json`，
  Apache-2.0）。
* COMET 的 advantage 解耦恒等式 `A_mode + A_inner = A_g`（自由臂按模式分组）、零方差门控、
  progressive exploration（`alpha` 线性退火 + 每 query 的 `sha256` 确定性裁决）、
  minimum-support（floor=0.05）、segment 各自归一化——都按官方 `trainers/*.py` 的结构复刻。

**降级 / 替身（离线拿不到，故用可注入接口 + 合成数据）**

* **路由模型（Qwen3-4B / GPU / OpenRouter）**：不可用。以 `RouterPolicy` 接口为注入点，
  离线默认是 `ReferenceRouterPolicy`（确定性启发式）或 `ParametricPolicy`（numpy 线性头，
  由离线拟合器训练）。**不是**训练好的 4B 路由策略。
* **hidden states / token logprobs**：不可用。以合成关键词特征 + 动作级 categorical
  分布（模式 + 每步 worker）替代 token 级自回归。README 不声称任何语义或预测质量。
* **子查询 / role / 依赖的生成**：真实 router 逐 token 生成；这里用确定性模板
  （`structure.py`），只保证结构形状，不保证自然语言质量。
* **任务奖励**：真实 `r_task` 来自 benchmark 判分。这里以「与参考启发式一致」为确定性
  合成信号（`data.py`），用于演示训练算法结构，**不衡量真实正确性**。
* **训练规模**：官方 3 阶段 A100 / verl；这里在 CPU 上对线性头做几百个决策点的小批量
  COMET-GRPO，仅说明算法可离线复现，不产出可部署权重。
* **未复现数字**：论文 5 领域平均 61.4% 及成本前沿不在此复现，也不声称接近。
* **延迟**：论文未定义延迟，本实现按 notes 结论不建模延迟（与 DeviceRouterBench 每步
  seconds 补测的关系见 issue #47 正文）。

## 许可与来源

本目录代码为 Apache-2.0 可自由使用。转抄的 Worker 目录 / 价格常量来自官方仓库
<https://github.com/LaughKing/RouteWeaver>（Apache-2.0），已在 `workers.py` 注释中标明版本号
（`alias-v1-2026-09-12`、`fixed-reference-2026-09-20`）。