# Feasibility-Condition 架构方案（据论文 · arXiv 2611.05394）

> *A Feasibility Condition for Confidence-Gated Tiered LLM Inference*（cs.AI，2026-09-15，单作者 position paper，21 页，明言不实现不评估）。
> 本文档为 **A. 架构方案**，据论文（notes/2611.05394-Feasibility-Condition.md + 原文章节/式号），不涉及实现代码。
> 注意：这是**理论/position paper**，研究「置信度门控的分层 LLM 推理何时值得做」，给出闭式可行性条件；**无实现、无代码、无数据集**（§1 明言）。

## 1. 路由算法与路由思想

### 1.1 决策单元

**per-query（二元检验/升级决策）**。把「是否把查询从前向层升级到后盾」建模为置信门控的二元检验：对前向模型产出的置信信号设阈值，高于阈值本地解决、否则升级（selective prediction / learning-to-defer）。

### 1.2 输入信号

- **ROC 操作点 `(f, s)`**：灵敏度 `s = Pr(escalate | forward model wrong)`、误升级率 `f = Pr(escalate | forward model correct)`（路由规则抽象为 ROC 上一个点）。
- **架构成本比 `κ = c_L / c_D`**（式(2)）：`c_L` = 前向层一次 forward 的边际成本、`c_D` = 一次升级到后盾的边际成本。
- **workload 三元组 `(q, u, δ)`**：`q` = 前向模型准确率、`u` = 后盾误差率、`δ` = 可容忍的超额误差。

### 1.3 打分 / 预测方式

**无打分/无训练**——纯闭式推导：升级率 `e = s(1-q) + f·q`（式(1)）；级联误差 `E_cascade = (1-q)(1-s) + u·e`（式(4)）；可行性条件 `κ < 1 - e_q`（命题 1，式(6)），其中 `e_q` 是满足质量约束的最小升级率。

### 1.4 路由规则

`confidence ≥ threshold → 本地解决`，否则升级到上一级，最终到 datacenter 后盾。查询在**能接受它的最低层**被解决。**多层级**是 §10.1 的**组合论证**（"each seam in a chain is a two-tier decision subject to its own instance of Proposition 1"），论文只证明两层级（单一 seam）。

### 1.5 训练信号 / 目标函数

**无训练、无目标函数优化**。判定是「存在性」：存在同时满足成本约束(3)与质量约束(5)的操作点 ⟺ `κ < 1 - e_q`。夹在两个闭式阈值之间：信号无关下界 `κ*_floor = δ/[(1-q)-u]`（推论 1）、完美信号上界 `κ*_ceil = 1 - [(1-q)-u-δ]/(1-u)`（推论 2）。

### 1.6 失败模式与降级

- **仅两层级证明**：多层级链未证明，仅组合论证（§10.1，conf. moderate）。
- **只覆盖 generate-then-judge 级联**：predictive router（生成前路由）明确排除（§10.1）。
- **ROC 中段未封闭求解**：`e_q` 的中间曲线只给上下界，一般 ROC 需自备参数化（§10.1）。
- **无实验/代码/数据**：仅数值示例（§6.5 worked point q=0.6, u=0.05, δ=0.02）。

### 1.7 质量 / 成本 / 延迟口径（引原文）

- **质量**（§6.1，式(4)/(5)）：级联误差 `E_cascade = (1-q)(1-s) + u·e = (1-q)(1-s) + u·[qf + (1-q)s]`，约束 `E_cascade ≤ u + δ`。＝ **误差率/准确率（selective-prediction 风险-覆盖口径）**，无具体数据集。
- **成本**（§2.4，式(2)）：*"Let c_L be the marginal cost of resolving a query on the forward tier and c_D the marginal cost of an escalation to the backstop, both in the operator's binding currency (money, energy, or throughput). We define the architecture cost ratio κ = c_L/c_D"* ＝ **复合（抽象"边际成本"标量）**，绑定货币可为 money/energy/throughput。
- **成本是否含延迟**：**是**（§10.1）。
- **延迟三选一**：**(B) 并入成本**（§10.1 *"Cost is a single scalar, and latency is folded into it."*；*"The ratio κ collapses money, energy, throughput, and latency into one number."*）。

> 帕累托维度 = **质量（误差率/准确率）× 成本（κ 标量，成本内已折叠延迟）二维**。论文明言单标量 κ 无法同时刻画 compute cost 与 wide-area round-trip latency 的独立权衡，多目标版本留作未来工作（§10.1、§12）。端边云三层（local/edge/regional + datacenter 后盾）。

## 2. 关键定义速查

| 符号/组件 | 定义 | 出处 |
|---|---|---|
| `(f, s)` | ROC 操作点：误升级率 / 灵敏度 | §2.3 |
| `e` | 升级率 `s(1-q) + f·q` | 式(1) |
| `κ` | 架构成本比 `c_L / c_D` | 式(2) |
| `E_cascade` | 级联误差 `(1-q)(1-s) + u·e` | 式(4) |
| 可行性条件 | `κ < 1 - e_q` | 命题 1，式(6) |
| `κ*_floor` | 信号无关下界 `δ/[(1-q)-u]` | 推论 1，式(7) |
| `κ*_ceil` | 完美信号上界 `1 - [(1-q)-u-δ]/(1-u)` | 推论 2，式(8) |
| `N*` | 自一致性样本预算下界 `δ/(κ[(1-q)-u])` | 式(9) |
| 三层链 | local/edge/regional 前向 + datacenter 后盾 | §2.1 / Fig 1 |
| 阈值路由 | `confidence ≥ θ` 本地解决，否则升级 | §2.3 |