# Structure-Aware-Uncertainty 架构方案（据论文 · arXiv 2612.22031）

> *Structure-Aware Uncertainty in LLM Code Generation: From Error Prediction to Agentic Routing*（cs.SE，2026-12-14，预印本）。
> 本文档为 **A. 架构方案**，据论文（notes/2612.22031-Structure-Aware-Uncertainty.md + 原文章节/式号），不涉及实现代码。
> 注意：这不是「给定 query 选模型」的经典成本-延迟路由器；它是**端-云 coding-agent 路由**——先做「结构感知不确定度」错误预测，再把**最危险的 Python patch** 路由到更强云端 LLM，例行步骤留本地。

## 1. 路由算法与路由思想

### 1.1 决策单元

**per-patch（Python 编辑 patch 粒度）**。RQ4 把函数级错误预测器无监督迁移到仓库级 coding agent，对每个可解析的 Python 编辑 patch 打分；浏览/命令行等例行步骤不参与路由、留在本地。§IV-D：把「风险最高的 10%–25% patch」路由到云端 GLM-5.3，其余留在本地 open-weight LLM。

### 1.2 输入信号

三阶段管线组织的**结构感知不确定度表示**（§II），不直接吃 query 文本：

- **Stage ① 逐 token Shannon 熵**（式 (1)）：`H_t = −Σ_v p_t(v) log p_t(v)`，全词表、解码时即可算、无需跑测试。
- **Stage ② 行级 upper-quantile 聚合**（式 (2)）：每非空行一个摘要，metric ∈ {Line Mean, Median(P50), P75, P90, P95, Max}；上分位抗常规语法 token 稀释。
- **Stage ③ AST 结构维度**（式 (3)）：行按 **statement type × nesting depth × reverse depth** 归入 type-and-depth cell（Table I 11 类语句；depth 分箱 0/1/2/3/4+；reverse depth = depth_max − depth）。
- **29 特征**（§IV-C / Figure 6 / Table VIII）：8 全局 + 9 cell 分位 + 12 轴向。

### 1.3 打分 / 预测方式

**per-model Logistic Regression + Random Forest 取平均**（"Combined"，§IV-C），输入 29 特征，输出风险分 [0,1]，预测函数级代码错误（LOBO 交叉基准均值 ROC-AUC 0.7065）；RQ4 对该预测器做**无监督特征对齐**后给 agent patch 打分。

### 1.4 路由规则

- **只路由可解析的 Python 编辑 patch**：浏览/命令等例行步骤留在本地（§IV-D）。
- **无监督特征对齐**：用少量**无标签** agent patch，把 29 个特征经分位数映射对齐到函数级分布（RQ4）。
- **阈值**：对齐后风险的 **10% / 25% / 50%** 分位；`patch 风险 > 阈值 → 云端 GLM-5.3`，否则留本地（§IV-D）。

### 1.5 训练信号 / 目标函数

**监督学习（有训练、非 router 训练）**：预测器在函数级程序 ＋ 二值正确标签上训练（`passes every test → correct`，§III-B）。**无显式质量-成本权衡目标函数**——cost 在 RQ4 是「路由效率」指标，不是优化目标；阈值是预算分位数而非成本优化的产物。

### 1.6 失败模式与降级

- **跨分布漂移**：函数级特征尺度 ≠ agent patch 特征尺度，靠无监督对齐桥接（RQ4）；对齐质量依赖少量无标签样本代表性。
- **延迟/成本口径窄**：成本只算 cloud API calls + tokens（§IV-D2），本地推理成本、端到端延迟均未建模（延迟全文 0 命中）。
- **复现包需登录**：正文复现包是匿名 4open.science 仓库，需登录/评审 token 才可取源码。

### 1.7 质量 / 成本 / 延迟口径（引原文）

- **质量**（§III-B）：*"A generated program is labeled correct if it passes every test case and incorrect if any assertion, runtime exception, or timeout occurs."*；RQ4 用 pass rate / Core Pass Rate / Strict Pass Rate 与 *"Gap Recovery = (Routed−Local)/(Cloud−Local)"*。＝ **功能正确率（Pass Rate，二值）**。
- **成本**（§IV-D2）：*"Across both benchmarks, we measure cloud cost by the number of API calls and tokens."* ＝ **算力/计算量（cloud API 调用次数 + token 量）**，**非货币**（全文 0 命中 $/dollar/USD/price；§VI "cloud budget" 是抽象预算）。
- **成本是否含延迟**：**否**（逐字无 latency/delay/RTT/time 作成本字眼）。
- **延迟三选一**：**(C) 完全缺失·未定义**（全文 latency/delay/RTT/wall-clock/response time 均 0 命中）。

> 帕累托维度 = **质量(pass rate / Gap Recovery) × 成本(cloud calls + tokens) 2D**，延迟缺轴。端-云（本地 open-weight LLM 14B–35B vLLM + 云端 GLM-5.3）。

## 2. 关键定义速查

| 符号/组件 | 定义 | 出处 |
|---|---|---|
| `H_t` (token 熵) | 逐 token 全词表 Shannon 熵，自然对数 | 式(1) / §II |
| Line metrics | 每非空行 Mean/Median/P75/P90/P95/Max | 式(2) / §II |
| type-and-depth cell | (statement type, depth bin, reverse-depth bin) 行分组 | 式(3) / Table I |
| 29 特征 | 8 全局 + 9 cell 分位 + 12 轴向 | §IV-C / Fig 6 / Table VIII |
| Combined 预测器 | per-model LR + RF 平均，输出风险 [0,1] | §IV-C |
| 无监督对齐 | 无标签 agent patch → 分位数映射到函数级分布 | §IV-D |
| 路由阈值 | 对齐后风险 10%/25%/50% 分位 | §IV-D |
| 端/云 endpoint | local = 本地 open-weight LLM；cloud = GLM-5.3 | §IV-D2 |
| Gap Recovery | (Routed−Local)/(Cloud−Local)，相对云-only 差距回收 | §IV-D2 |