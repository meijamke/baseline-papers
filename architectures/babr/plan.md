# BABR 架构方案（据论文 · arXiv 2612.02027）

> *BABR: Trajectory-Cost Optimization for Multi-Stage LLM Routing with Finite-Sample Deployment Guarantees*（AAAI 2027 主赛道）。
> 本文档为 **A. 架构方案**，据论文（notes/2612.02027-BABR.md + 原文章节/式号），不涉及实现代码。

## 1. 路由算法与路由思想

### 1.1 决策单元

**per-step / per-model-call**。多阶段级联（fixed chain 或 skip-connected DAG）中，**每次模型调用后**观察当前输出，选择 `commit`（提交当前答案）/ `continue`（升级到某后继模型）/ `defer-human`（转人工）。

### 1.2 输入信号

当前路径状态 `s`（已调用的模型序列）的**合法路径特征** `F_s`：每端点缓存模型输出的置信家族信号（conf/uncertainty/entropy/margin）+ 查询静态特征 + 两两一致性；以及校准后的 commit-risk 预测 `p_s = P(该模型错 | 合法路径特征)`。

### 1.3 打分 / 预测方式

- **continuation-aware dual Bellman 控制**：把即期动作成本与下游 continuation value 联合进决策（Eq.4/5）。对偶变量（shadow prices）`μ,ν` 分别对应 selective-risk 与 automation-coverage 约束。
- 每个状态的价值 `V_s = min(Q_commit, Q_defer, min_j [c_j + g_{s→j}(F_s)])`，其中 continuation value `g_{s→j}` 只用**当前路径特征**预测下游价值（不含下游信号）。

### 1.4 路由规则

对固定对偶价 `(μ,ν)`，产生 **commit–continue–defer 分区**（Theorem 1）：风险足够低 → commit；否则若最佳后继 continuation 价值足够高 → continue；否则 → defer-human。skip 边使「升级到哪个后继」也由 query 决定。

### 1.5 训练信号 / 目标函数

- **目标**：在 **selective risk ≤ α** 与 **minimum automation coverage ≥ κ** 联合约束下，最小化**期望轨迹成本**（Eq.1–3）。轨迹成本 = 累积模型调用成本 `c_v` + 人工 deferral 成本 `h`。
- **边界自适应策略生成**（§Boundary-adaptive policy generation，Eq.6）：固定 coverage-price 阶梯与搜索预算，只对证书相关的转移自适应探测 risk-price。
- **证书感知选择 + 独立一次性证书**（Eq.7/8）：冻结候选类后，在 `D_opt` 上精确最小化经验轨迹成本（证书感知准入缓冲），再在 `D_cert` 上一次性出 Clopper–Pearson 证书。

### 1.6 理论保证

- **Theorem 1**：结构化动作分区（commit/continue/defer 阈值结构）。
- **Theorem 2**：类内总体成本近最优（Eq.9，精确最小化冻结类经验成本 + 有限样本加性项）。
- **Theorem 3**：一次性风险与覆盖证书（Eq.10，返回「已证书但无效策略」的概率 ≤ δ）。

### 1.7 质量 / 成本 / 延迟口径（引原文）

- **质量**：正确性（exact match）——*"Correctness is defined by exact option-letter match on MMLU and normalized exact match on HotpotQA"*；约束口径 = selective risk（自动化答案的条件错误率）+ automation coverage（自动化比例）。
- **成本**：**轨迹成本**（A10 等值 GPU-seconds）——*"the cumulative trajectory cost incurred before the system produces a final automated response or defers the query to a human reviewer"*。本地模型=4-bit 量化 A10 的 aggregate GPU-hours；GPT-5.4 token 费用按 `r_A10=$0.203/A10 GPU-hour` 换算成 GPU-seconds；`h = m·c_GPT`，`m ∈ {0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 10}`（部署场景参数，非声称的普适人工成本）。
- **延迟**：**未定义**——latency 仅 intro 一句（*"models differ markedly in capability, latency, and cost"*），不进成本/约束/目标。

> 帕累托维度 = certified cost-coverage 前沿（轨迹成本 vs 自动化覆盖率），质量作为约束（risk ≤ α）而非自由轴。拓扑：本地（A10 4-bit Llama-3.2-3B/Qwen3-14B/Llama-3.3-70B）+ 云（GPT-5.4）+ 人工 deferral。

## 2. 关键定义速查

| 符号 | 定义 | 出处 |
|---|---|---|
| `commit/continue/defer` | 三种动作 | Abstract/§Methodology |
| `c_v` / `h` | 模型调用成本 / 人工 deferral 成本 | §Problem |
| `α` / `κ` | selective-risk 上界 / 自动化覆盖率下界 | Eq.2/3 |
| `μ` / `ν` | 两约束的 shadow prices | Eq.4 |
| `V_s` / `Q_commit` / `Q_defer` / `g_{s→j}` | 状态价值 / commit 值 / defer 值 / continuation 值 | §Continuation-aware Bellman |
| `S` | 特征成本尺度 | Eq.6 |
| Clopper–Pearson 区间 | risk upper / coverage lower 证书 | Eq.7/8 |
| Theorem 1/2/3 | 分区结构 / 近最优 / 有限样本证书 | §Theoretical Guarantees |