# RSI-Router 架构方案（据论文 · arXiv 2609.34712）

> *RSI-Router: Evolving Subtask-Level LLM Routing and Skills for Cost-Efficient Agents*。
> 本文档为 **A. 架构方案**，据论文（notes/2609.34712-RSI-Router.md + 原文章节/式号），不涉及实现代码。
> 注意：RSI-Router 是 **agentic 任务「任务内大-小模型协同」的子任务级路由**，决策单元是**执行步/子任务**，非任务级（HybridLLM/RouteLLM）、也非每步独立 RL（Router-R1）。

## 1. 路由算法与路由思想

### 1.1 决策单元

**per-execution-step（子任务级）**。一次 agentic 任务被切分为若干「目标相近」的执行步（子任务 subtask）；路由在**每一步**为大模型 L=DeepSeek-V4.1-Flash 或小模型 S=Qwen3.5-9B 指派其一。核心思想：*"within-task large–small model collaboration, as smaller models can handle some stages even when they cannot solve the full task"*（§1）。

### 1.2 输入信号

**路由上下文（routing context）**：§2.1——*"This context contains the user query, the interaction history from the previous few steps, and the previous subtask prediction."* 论文在 §3.1 明言取**前 3 步**历史（*"using the interaction history from the previous 3 steps"*）。另需**子任务定义 + 识别规则**（subtask set `S`，由 Stage ① 挖掘）。

### 1.3 打分 / 预测方式

**无学得的路由器、无嵌入、无 logprob 信号**。推理时由**小模型 S 本身充当路由器**（§2）：*"at inference time, a small model serves as the router, identifying the upcoming subtask, selecting its assigned model, and appending the corresponding execution skills"*。预测输出 = 下一步的子任务标签（离散分类，非标量打分）；论文未定义数值置信度。

### 1.4 路由规则

§2.1：*"Before each execution step, the small model predicts the upcoming step's subtask … The router then selects the assigned model, appends only the skill text matching the predicted subtask and selected model to its input, and invokes it to generate the response."* 即「预测子任务 → 按 `RoutingStrategy`（subtask→model 映射）选模型 → 只拼 `(子任务, 模型)` 匹配的那条 skill → 调用生成」。子任务级指派由演化得到的**路由策略**决定，非每步实时权衡。

### 1.5 训练信号 / 目标函数

- **无参数训练**：路由策略与 skill 都由大模型 proposal agent（Codex，§3.1）**生成**，非梯度优化；**演化目标 = 最大化任务性能 + 最小化推理成本**（§2.1），以**帕累托种群**承载，**无单一标量目标函数/损失式**。
- **演化信号**：执行轨迹（trajectories）+ 每任务反馈（per-task feedback）只来自训练集；验证集性能+成本指导种群更新（§2.1/§3.1）。

### 1.6 四阶段演化（§2.2，G=6 轮）

1. **Subtask Mining**：从训练轨迹划分执行目标→定义/聚类子任务→派生识别规则；第 2 轮起 retain/split/merge 更新；重放轨迹校验可识别性。
2. **Routing Strategy Evolution**：proposal agent 并行生成 **N=4** 个多样化模型指派候选，从共享 skill 库选择性继承 skill。
3. **Model-Specific Skill Evolution**：对比候选路由与大模型-only 轨迹（同任务），诊断「失败/冗余」，refine/生成 `(子任务, 模型)` 专属 skill。
4. **Pareto-Optimal Router Selection**：验证集性能+成本联合比较历史与新路由，非支配者成帕累托种群 `P`、被支配者入 archive `A` **作负例**（后续轮不重提议）。

### 1.7 质量 / 成本 / 延迟口径（引原文）

- **质量**：§3.1——*"We report task success rate (%) on all benchmarks except WebShop, where we use reward (0–1)."* ＝ 成功率（%）/ 奖励（0–1）。
- **成本**：§3.1——*"Costs are reported in USD using the official DeepSeek-V4.1-Flash input and output prices. We estimate the corresponding small-model prices using a fixed 1:30 reference ratio informed by GPU-hour measurements on H200 … Costs include all test-time LLM calls and tokens, including subtask routing and skill context."* ＝ **纯货币 $/token**；大模型具体单价——论文 notes §3.1 只给「官方输入/输出价」口径、未给具体美元数字（**无法溯源**，实现用占位价，代码 docstring 已诚实声明）；小模型按 **1:30** 固定参考比（附录 C 估算，非官方价）；**含路由与 skill 上下文 token**。
- **延迟**：**论文未明确定义**（全文为「性能-成本」二元框架，无端到端延迟/TTFT/时间字眼）。延迟三选一 = **(C) 缺失·未定义**。

> 帕累托维度 = **质量（成功率/reward）× 成本（USD）二维，无延迟维**；端边云映射：大模型≈云/边、小模型≈端，子任务级分工。基准：ALFWorld / ScienceWorld / WebShop / SWE-bench Verified / Terminal-Bench 2.0。

## 2. 关键定义速查

| 符号 | 定义 | 出处 |
|---|---|---|
| L / S | DeepSeek-V4.1-Flash / Qwen3.5-9B | §3.1 |
| 子任务集 `S` | 定义 + 识别规则（Stage ① 产物） | §2.1/§2.2 |
| 路由上下文 | user query + 前 3 步历史 + 上一步子任务预测 | §2.1/§3.1 |
| `RoutingStrategy` | subtask → {L, S} 指派（Stage ② 候选、Stage ④ 个体） | §2.2 |
| `Skill` | `(子任务, 模型)` 专属执行指引（Stage ③ 产物） | §2.2 |
| 帕累托种群 `P` / 负例 archive `A` | 非支配路由 / 被支配路由（作负例） | §2.1 |
| G / N / K | 演化 6 轮 / 每轮 4 候选 / 前 3 步历史 | notes + §3.1 |
