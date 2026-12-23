# Delegent 架构方案（据论文 · arXiv 2611.33098）

> *Delegent: A Multi-Agent Harness That Reduces Cost without Sacrificing Performance*。
> 本文档为 **A. 架构方案**，据论文（notes/2611.33098-Delegent.md + 原文章节/式号），不涉及实现代码。
> 注意：Delegent **不是**「给定 query 选模型」的经典路由器（非 FrugalGPT/RouteLLM 整任务路由）；它是**端-云多智能体 harness**——按**角色**路由模型调用、把**子任务**委派给本地 SLM，无 router、无训练。

## 1. 路由算法与路由思想

### 1.1 决策单元

**per-subtask（委派粒度）**。frontier 模型主导每个任务，把「易 legwork 子任务」（查代码、跑测试、搜语料）委派给本地 SLM 子代理；frontier 独自产出最终答案。§1：*"the frontier model always leads the execution and delegates easy subtasks to the SLM"*。区别于 §6 所述 cascades/routers 的「整个任务交给一个模型」。

### 1.2 输入信号

任务/问题（编码=仓库 issue；搜索=问题）＋ 工具集 + 一段**短指令**（Appendix A）告诉 frontier 该委派什么。**无质量/成本/难度预测信号**——委派「什么」由 frontier 模型自主判断。

### 1.3 打分 / 预测方式

**无打分、无预测器、无 learned router**。指派是**确定性按角色**的：§2 *"routes each call according to the model that the call names. Calls from the main loop go to the frontier model, and calls from the subagents and the auxiliary model go to the SLM."* 两模型自由替换（training-free，§1）。

### 1.4 路由规则

- **relay 按角色路由**（§2）：主循环调用→frontier 模型；子代理/辅助模型调用→SLM。frontier 每次调用带同一 prompt-cache key；SLM 经 vLLM proxy 每个子代理钉到一个 GPU replica 保持前缀缓存。
- **report 回流**（§2）：*"The frontier model's context receives only the final report of a subagent and none of its tool outputs."* 搜索场景对每行证据在原文做 verbatim lookup。
- **frontier 独产最终答案**（§2）：任何 SLM 输出都先经 frontier 读核。

### 1.5 训练信号 / 目标函数

**无训练、无显式优化目标函数**。目标 = **降 frontier 成本且任务性能不损失（parity）**（§1/§7 *"with no loss in task performance"*、*"No claim of improved performance"*），非帕累托前沿式权衡。成本下降量随 legwork 增长（§1 *"savings grow with the legwork"*）。

### 1.6 失败模式与降级

- **delegation 变慢**（§4/§7）：median short coding task ~2× 慢，取决于本地 GPU；不适用交互式低延迟。
- **SLM 不免费**（§7）：本机 GPU 有购买/能耗成本；论文只对编码按 Chutes API 折算，搜索日志无 per-call token 计数故未量化。
- **覆盖有限**（§7）：主要用 GPT-6.1-Sol high effort；Claude Opus 5.5 只在 DeepSWE、2B SLM 只在编码。

### 1.7 质量 / 成本 / 延迟口径（引原文）

- **质量**（§3 Metrics）：*"A coding task is resolved if the final patch passes the task's hidden tests. A search answer is graded against the gold answer by GPT-6.1-Sol at low effort …"* ＝ **任务成功率（Solved，二值）**；主张「no loss」（parity），不主张增益。
- **成本**（§1/§3）：*"By cost, we mean what the frontier model is charged, with prompt caching taken into account"*；cost 式 `cost = $2·T_in^uncached + $0.10·T_in^cached + $10·T_out`（T 为百万 token，output 含 reasoning）＝ **纯货币 $/token**；SLM 另按 Chutes API $0.039/M 输入、$1.25/M 输出（仅编码）。
- **延迟**（§3/§4）：*"Latency is wall-clock time per task."* ＝ **(A) 独立报告轴**（非目标、非成本成分）；delegation 使任务变慢。

> 帕累托维度 = **质量(task 成功率) × 成本($/token frontier cost) 2D**，延迟仅报告不入前沿；端-云协作（本地 SLM + 云端 frontier）。

## 2. 关键定义速查

| 符号/组件 | 定义 | 出处 |
|---|---|---|
| relay | Claude Code 与模型之间的按角色路由层（说 Anthropic Messages API） | §2 |
| role | 主循环→frontier（云）；子代理/辅助→SLM（端） | §2 |
| brief | frontier 写给子代理的委派指令 | §2/Table4 |
| Delegate 工具 | 委派一个聚焦搜索子任务的工具 | §2 |
| AREX-Turbo 子代理 | 4 工具（search/visit/update_context/finish）循环 | §2/§3 |
| evidence check | 报告中每行证据在原文 verbatim lookup | §2 |
| prompt caching | frontier 每任务同一 cache key；SLM 前缀缓存 | §2 |
| frontier models | GPT-6.1-Sol（high）/ Claude Opus 5.5（xhigh） | §3 Models |
| SLM models | Qwen3.8-27B-FP8 / MiniCPM5-2B | §3 Models |