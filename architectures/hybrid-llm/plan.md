# Hybrid-LLM 架构方案（据论文 · arXiv 2404.14618）

> *Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing*（ICLR 2024）。
> 本文档为 **A. 架构方案**，全部内容**据论文**（notes/2404.14618-Hybrid-LLM.md + arXiv 原文章节/式号），不涉及实现代码。

## 1. 路由算法与路由思想

### 1.1 决策单元

**per-query**。每个查询 `x` 在「edge 端小模型 `S`」与「cloud 端大模型 `L`」之间二选一，且**每个查询只调用一个 LLM**（论文 §2.1 明确区别于 ensemble/cascade 的多模型调用）：
> "Our work provides high quality responses while always making a single LLM call for all queries and will thus incur much lower computational cost than both of these works on average."（§2.1）

### 1.2 输入信号

查询文本 `x`。训练时另需小/大模型对该查询的响应 `S(x)`、`L(x)` 及其 BART score 以构造标签；推理时**仅需 `x` 经 router 编码器一次前向**得到分数。

### 1.3 打分 / 预测方式

- Router 本体是一个 **BERT 风格编码器**：*"Queries are routed using a BERT-style encoder model (e.g., DeBERTa)"*（§3）；实验用 **DeBERTa-v3-large（300M）**（§4.1）。
- Router score 目标是估计 **`Pr[H(x) ≥ 0]`**（§3 "Router Score"），即「小模型响应质量不低于大模型」的概率；score 对 easy query 取大值。
- 单次前向即得分数，开销相对大模型自回归解码可忽略（§3、§4.4）。

### 1.4 路由规则

测试时用一个**可调分数阈值 τ** 分离 easy / hard（§4.5）：
> "All queries with router score higher than the threshold will be routed to the small model. Thus the threshold is a user-defined parameter controlling the achieved efficiency-performance trade-off."

即：`score(x) > τ → S`（小模型）；否则 `→ L`（大模型）。τ 可在测试时**动态调节**以按需权衡质量/成本，无需重训 router。

### 1.5 训练信号（三种标签，§3，式(1)–(4)）

- **确定式（§3.1，Eq.1 前）**：`y_i^det = 𝟙[q(S(x_i)) ≥ q(L(x_i))]`，每查询对两模型各采 1 条响应。
- **概率式（§3.2，Eq.2 前）**：`y_i^prob := Pr[H(x_i) ≥ 0] = E[𝟙[q(S(x_i)) ≥ q(L(x_i))]]`，多采样均值软标签，吸收 LLM 解码的随机性。
- **数据变换（§3.3，Eq.3/4 前）**：`y_i^trans(t) := Pr[H(x_i) ≥ −t] = Pr[q(S(x_i)) > q(L(x_i)) − t]`（`t>0`），用于小模型显著弱于大模型的失衡情形；`t* = argmax_t (1/N²) Σ_{i,j} |y_i^trans(t) − y_j^trans(t)|`（网格搜索），再用 `y_i^trans(t*)` 训练（Eq.4）。

### 1.6 目标函数

三种 router 均用 **binary cross-entropy（BCE）** 训练（Eq.1 / Eq.2 / Eq.4），区别仅在标签；`t*` 由 Eq.3 的 spread 目标网格搜索确定。

### 1.7 质量 / 成本 / 延迟口径（引原文）

- **质量**：BART score（§2.3）：*"We use the BART score … to evaluate response quality"*；`q(z), q:Z→R` 表示模型响应 `z` 的 BART score；quality gap `H(x) := q(S(x)) − q(L(x))`（§3）。
- **成本**：cost advantage = **路由到小模型的查询占比**（§2.3，无量纲代理）：*"we define cost advantage as the percentage of queries routed to the smaller model"*。论文明言绝对成本 "may be expressed using a variety of metrics, including latency, FLOPs, energy consumption, etc."，但弃用绝对口径、改以占比作统一代理；§3 脚注 3 亦称 "We term the fraction of queries routed to the small model as the cost advantage"。
- **延迟**：**缺失·未定义（作为路由权衡轴）**。latency 只出现在 §2.3 被弃用的「绝对成本表达方式」列表与 §4.4 "Router Latency"（仅测 router/LLM 每查询 latency 证明 router 开销可忽略，Table 2），全文无「质量-延迟」可调权衡曲线。

> 帕累托维度 = **质量(BART score) × 成本(cost advantage 占比) 2D**；不含独立延迟轴。

## 2. 关键定义速查

| 符号 | 定义 | 出处 |
|---|---|---|
| `q(z)` | 响应 `z` 的 BART score（质量） | §2.3 |
| `H(x)` | `q(S(x)) − q(L(x))`（quality gap） | §3 |
| easy query | 小模型响应质量接近大模型的查询 | §3 |
| `y^det / y^prob / y^trans(t)` | 三种训练标签 | §3.1/3.2/3.3 |
| `τ` | 用户可调路由阈值 | §4.5 |
| cost advantage | 路由到小模型的查询占比 | §2.3 |
