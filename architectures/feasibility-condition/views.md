# Feasibility-Condition 架构视图 + 设计视图（据架构方案 · arXiv 2611.05394）

> 本文档为 **B. 架构视图 + 设计视图**，依据 `plan.md`（论文），**不是据实现代码**。4+1 视图（据代码）见 `code-4plus1.md`。

## 第一部分 · 架构视图（系统级结构与抽象）

### 视图说明

描述「置信门控分层推理」的理论模型：三层前向链（local/edge/regional）＋ datacenter 后盾；每层把「是否升级」建模为 ROC 上一个二元检验操作点；可行性由闭式条件 `κ < 1 - e_q` 夹在 signal-agnostic 下界与 perfect-signal 上界之间判定。受众 = 架构师 / 集成方。

### 系统上下文 / 角色与边界

```mermaid
flowchart LR
    Q[查询] --> L[local 前向层]
    L -->|conf≥θ_L| OUT[本地解决]
    L -->|否则升级| E[edge 前向层]
    E -->|conf≥θ_E| OUT
    E -->|否则升级| R[regional 前向层]
    R -->|conf≥θ_R| OUT
    R -->|否则升级| D[datacenter 后盾]
    D --> OUT
```

| 角色 | 位置 | 职责 |
|---|---|---|
| 前向层（local/edge/regional） | 端→边→区域 | 对查询做一次 forward pass 并产出置信信号；设阈值接受或升级 |
| datacenter 后盾 | 云 | 兜底解决所有被升级的查询（误差率 u）|
| 置信信号 | 前向模型 | 判断是否本地解决（selective prediction / learning-to-defer）|
| 成本模型 | 理论 | `κ = c_L/c_D` 分隔本地前向代价与升级代价 |

### 系统级分层与关键抽象

- **关键抽象**：把路由决策抽象为 **ROC 上的一个操作点 `(f,s)`**，把架构抽象为 **成本比 `κ`**，于是「何时值得分层」变成**闭式可行性条件**，与具体信号/模型实现解耦。
- **两级的「seam」**：论文只证明两层级（前向层 vs 后盾）的命题 1；三层链是 §10.1 的**组合论证**——每个 seam 一个两层级实例，链可行 ⟺ 所有 seam 可行。

### 数据视角（数据是什么、从哪来、到哪去）

| 数据 | 来源 | 去向 | 时点 |
|---|---|---|---|
| workload (q, u, δ) | 部署工件的实测/设定 | 阈值 e_q / κ 边界计算 | 离线 |
| 成本 c_L / c_D | 部署成本（货币/能耗/吞吐） | κ | 离线 |
| ROC 曲线 | 信号模型（对角/完美/双正态） | 操作点扫描 → e_q | 离线 |
| 级联误差 E_cascade | 式(4) | 质量约束判定 | 离线 |
| 可行性判定 | `κ < 1 - e_q` | 三段划分（无条件/条件/不可能） | 离线 |
| 阈值路由 | `conf ≥ θ` | 升级/本地解决 | 在线 |

### 关键设计决策与原因（引论文）

1. **抽象为二元检验的 ROC 操作点**（§2.3）：把任何置信门控路由都降维为一个 (f,s) 点，使可行性判定与具体信号形式无关。
2. **成本比 κ 而非绝对成本**（§2.4）：`κ = c_L/c_D` 是归一化量，使结论对「绑定货币」的具体单位（money/energy/throughput）不敏感。
3. **夹在上下界之间**（推论 1/2）：`κ < κ*_floor` → 任何信号都可行；`κ ≥ κ*_ceil` → 完美信号也不可行；中间取决于信号质量——给出「何时值得分层」的充分/必要条件。
4. **延迟折叠进 κ**（§10.1）：单标量无法分开 compute cost 与 wide-area RTT 的独立权衡，多目标版本留作未来工作。
5. **generate-then-judge 而非 predictive router**（§10.1）：只研究「先生成再裁决」的级联，生成前路由明确排除。

### 训练 / 更新视图

- **无训练、无权重、无参数更新**——纯理论；结论是「只有把分层边界 co-design 进模型本身才能越过上界」。
- 自一致性样本预算（式(9)）说明健壮信号使 `κ → N·κ`，样本预算受 κ 约束。

## 第二部分 · 设计视图（模块/组件级设计）

### 模块职责与接口

| 模块 | 职责 | 关键接口 |
|---|---|---|
| workload | (q, u, δ) ＋ 非退化区校验 | `Workload(q, u, delta)` |
| 成本模型 | c_L/c_D → κ | `CostModel(c_L, c_D).kappa` |
| ROC | 操作点参数化（对角/完美/双正态） | `ROC.sweep(n) → [OperatingPoint]` |
| 升级率/级联误差 | 式(1)/(4) | `escalation_rate` / `cascade_error` |
| 闭式阈值 | 式(6)–(9) | `feasible` / `kappa_floor` / `kappa_ceil` / `sample_budget_floor` |
| 三段划分 | unconditional/conditional/impossible | `classify(kappa, w)` |
| 三层拓扑 | 逐 seam 命题 1 + 链可行 + 阈值路由 | `TierTopology.chain_feasibility` / `accepts` |
| 合成验证 | 双正态信号 → 经验操作点 → 暴力 vs 闭式 | `make_synthetic_queries` / `brute_force_min_escalation` |

### 依赖方向

`Workload/CostModel → 闭式量(condition) → ROC 扫描(roc) → κ 扫描与边界(sweep)`；`Workload+ROC → 三层拓扑(topology)`；`合成信号(synthetic) → 经验操作点 → 与闭式对拍`。**单向**：condition 不依赖 roc（e_q 一般值反依赖 roc 扫描），topology 组合 condition + roc。

### 数据结构

- `Workload { q, u, delta }`（校验 `0 < δ < (1-q)-u`）；`.gap = (1-q)-u`。
- `CostModel { c_L, c_D }`；`.kappa = c_L/c_D`。
- `OperatingPoint { f, s }`（校验 s ≥ f）。
- `FeasibilityResult { e, error, cost_ok, quality_ok, feasible }`。
- `Regime { kappa, floor, ceil }` → label ∈ {unconditional, conditional, impossible}。
- `ForwardTier { name, accuracy, local_cost }`；`SeamVerdict { tier, kappa, e_q, floor, ceil, feasible }`。

### 扩展点

- **ROC 参数化**：实现 `ROC` 接口接任意 ROC（对角/完美/双正态之外）。
- **cost 单位**：`CostModel` 只存标量 κ，绑定货币（money/energy/throughput）由调用方解释。
- **多层级链**：`TierTopology` 的 `forward_tiers` 可扩展任意层数（每 seam 一个命题 1 实例）。
- **阈值路由置信信号**：`accepts(conf, θ)` 抽象了「本地接受」，接真实信号只需提供 conf。