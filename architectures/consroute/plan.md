# ConsRoute 架构方案（据论文 · arXiv 2603.21237）

> *ConsRoute: Consistency-Aware Adaptive Query Routing for Cloud–Edge–Device LLMs*。
> 本文档为 **A. 架构方案**，据论文（notes/2603.21237-ConsRoute.md + 原文章节/式号），不涉及实现代码。

## 1. 路由算法与路由思想

### 1.1 决策单元

**per-query**。每个查询在端（DLM）/ 边（ELM）/ 云（CLM）三层中选一个 tier。核心思想：*"route each query to the cheapest model whose response is expected to remain semantically consistent with that of a stronger model"*（§IV-A）。

### 1.2 输入信号

query + 固定指令 + `[EOS]` 喂 DLM **prefill**，取 `[EOS]` 处隐状态 `h_T` 作查询表示（Eq.2）——**复用 DLM prefill，无额外 encoder**，KV 可复用（§IV-B）。

### 1.3 打分 / 预测方式

轻量 **MLP** `f_θ` 把 `h_T` 映射为「DLM 与更高层响应」的语义一致性预测 `Ŝ(x) ∈ [0,1]`（Eq.7），用 MSE 对融合软标签回归（Eq.8）。MLP 仅 5M 参数（§V-C1）。

### 1.4 路由规则

一致性与两个簇阈值比较（§IV-D 式(11) 后）：论文 Algorithm 1 Lines 6–11 给了逐字三分支（τ1>τ2）——`if Ŝ(x) > τ1 → DLM`、`else if Ŝ(x) > τ2 → ELM`、`else → CLM`（即"交给预期与更强模型语义一致的最便宜 tier"）；实现层面（代码 τ1/τ2 符号约定与论文对调，见 VERIFY C5）即 `Ŝ ≥ τ2 → device`、`τ1 ≤ Ŝ < τ2 → edge`、`Ŝ < τ1 → cloud`。

### 1.5 训练信号

- **一致性标签**（§IV-C）：reranker（Qwen3-Reranker-4B）测 DLM–CLM / DLM–ELM 响应的语义相似度（Eq.3），+ 增强信号（有参考答案用正确性规则；无参考答案用 DeepSeek-V3 judge，Eq.4）→ 统一标签（Eq.5）→ 融合标签（Eq.6）。
- **阈值**：K-means 聚类（elbow 定 K），每簇贝叶斯优化 `(τ1,τ2)` 最大化 `U = λ1·Acc − λ2·Latency − λ3·Cost`（Eq.9）；在线增量 BO 更新（Eq.10）。

### 1.6 目标函数

路由目标 = 尽量保持 CLM 的答案质量，同时大幅降低延迟与计算成本（§III-D 多目标）；用标量效用 `U = λ1·Acc − λ2·Latency − λ3·Cost` 实例化（Eq.9）。预测器损失 = MSE（Eq.8）。

### 1.7 质量 / 成本 / 延迟口径（引原文）

- **质量**：`Acc(π) = "average correctness of responses over all served queries"`（§III-C/§IV-D）；有参考答案则 exact match，否则 LLM judge 语义恰当性。
- **成本**：`Cost(π) = "total number of activated model parameters multiplied by the number of generated tokens"`（激活参数 × 生成 token，MoE 用激活 37B）；**无货币成本**。
- **延迟**：`Latency(π) = "expected end-to-end latency, which includes both computation time and communication delays"`（§III-C）；归一化 device=(0,0)、cloud=(100,100)；网络仿真 good/bad 两档（带宽/丢包/单向时延/DNS）。

> 帕累托维度 = **质量(正确率) × 成本(激活参数×token) × 延迟(端到端 ms) 三维齐全**；端边云三层。

## 2. 关键定义速查

| 符号 | 定义 | 出处 |
|---|---|---|
| DLM/ELM/CLM | 设备 Qwen3-1.7B / 边缘 Qwen3-14B / 云 Qwen3-32B | §I/§V-A |
| `h_T` | query+指令+`[EOS]` 的 DLM prefill 末 token 隐状态 | Eq.2 |
| `Ŝ(x)` | MLP `f_θ` 预测的一致性 | Eq.7 |
| 一致性标签 | reranker 相似度 + 增强信号（Eq.3–5）→ 融合（Eq.6） | §IV-C |
| `τ1, τ2` | 每簇双阈值（device/edge/cloud 分界） | §IV-D |
| `U` | `λ1·Acc − λ2·Latency − λ3·Cost` | Eq.9 |
| Acc / Latency / Cost | 正确率 / 端到端 ms / 激活参数×token | §III-C |