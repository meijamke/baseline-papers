# RSI-Router 终核 VERIFY.md（以论文原文为唯一事实）

> 终核工单 #95 组③。本文件**以论文原文为唯一事实**，逐项复核上一轮 `REVIEW.md` 的审视结论。
> **本组无独立 raw dump**（`raw/` 无 `2609.34712` 全文），按工单要求「回 notes 的原文逐字引用核实」：论文事实来源 = `notes/2609.34712-RSI-Router.md` 的**逐字引用**（§3.1 质量/成本）＋ `plan.md` 中标注了章节号的**逐字引用**（§1/§2/§2.1/§3.1）。凡仅见于 notes/plan **转述**、无逐字引文的数字（G=6、N=4），明确标注「无独立 dump，无法二次核实」。
> 只写本 `VERIFY.md`；不改 `REVIEW.md`/`plan.md`/`views.md`/`code-4plus1.md`/实现代码/共享汇总（文件隔离）。

## 一、汇总表

| # | 争议点（REVIEW 原结论） | REVIEW 原判定 | 终核归类 | 结论 |
|---|---|---|---|---|
| R1 | 大/小模型 L/S = DeepSeek-V4.1-Flash / Qwen3.5-9B | ✅ 一致 | 都不偏离 | 符合 |
| R2 | 推理依前 3 步历史（K=3） | ✅ 一致 | 都不偏离 | 符合（§3.1 逐字在） |
| R3 | 小模型当路由器（§2） | ✅ 一致（结构） | 都不偏离（结构）/ 论文未规定（默认 predictor 替身） | 符合 |
| R4 | 路由 = 预测子任务→选模型→拼 skill（§2.1） | ✅ 一致 | 都不偏离 | 符合（§2.1 逐字在） |
| R5 | 未知子任务兜底到大模型 | ✅ 一致（安全默认） | **论文未规定=实现选择** | REVIEW「安全默认」正确，但非论文明文 |
| R6 | Stage④ 帕累托 + 被支配作负例 | ✅ 逐字一致 | 都不偏离 | 符合 |
| R7 | G=6 / N=4 | ✅ 一致 | 都不偏离（**无法二次核实**） | notes 转述，无逐字引文 |
| R8 | 成本=纯货币 $/token，含路由+skill 上下文（§3.1） | ✅ 逐字一致 | 都不偏离 | 符合（逐字在） |
| R9 | 小模型 1:30 参考比 | ✅ 一致 | 都不偏离 | 符合（逐字在） |
| R10 | 质量 = 成功率/reward（§3.1） | ✅ 逐字一致 | 都不偏离 | 符合（逐字在） |
| R11 | 延迟未定义 → 未实现独立延迟轴 | ✅ 如实反映 | 都不偏离 | 符合（notes 明言） |
| R12 | 大模型官方价 $0.30/$1.20（plan.md 附录 C） | （REVIEW gap #5 建议注入） | **文档偏离论文/无法判定** | notes 逐字引文**无**具体数字 |
| R13 | 降级项：Codex 四阶段→确定性规则+合成数据 | 降级 | 论文未规定=实现选择（离线替身） | 属实，非伪造 |
| R14 | 降级项：真实轨迹→合成成功位 | 降级 | 论文未规定=实现选择 | 属实 |
| R15 | 降级项：skill 收益 boost=0.05 合成参数 | 降级 | 论文未规定=实现选择 | 属实 |
| R16 | gap #2 子任务识别无跨轮修订（mine 只调一次） | gap | 都不偏离（结构降级，属实） | 属实 |

## 二、逐项展开

### R1 模型对

**论文原文**：`notes/2609.34712-RSI-Router.md:4` *"大模型 L=DeepSeek-V4.1-Flash，小模型 S=Qwen3.5-9B"*。
**代码**：`models.py:19-20` `LARGE_MODEL_ID="DeepSeek-V4.1-Flash"`、`SMALL_MODEL_ID="Qwen3.5-9B"`。
**结论**：**都不偏离**。

### R2 前 3 步历史（K=3）

**论文原文**：`plan.md:15` §3.1 逐字 *"using the interaction history from the previous 3 steps"*；`notes:4` *"依前 3 步历史预测子任务"*。
**代码**：`models.py:28` `HISTORY_STEPS=3`；`router.py:40` `history[-HISTORY_STEPS:]`。
**结论**：**都不偏离**。

### R3 小模型当路由器

**论文原文**：`plan.md:19` §2 逐字 *"at inference time, a small model serves as the router, identifying the upcoming subtask, selecting its assigned model, and appending the corresponding execution skills"*。
**代码**：`router.py:25-31` `SubtaskPredictor` 注入接口；默认 `RuleBasedSubtaskPredictor`（`router.py:34-52`）。
**结论**：**都不偏离**（结构上「小模型当路由器」以可注入接口承载）；默认规则式预测器属**论文未规定=实现选择**（离线替身，接真实 Qwen3.5-9B 只需替换 predictor，README §六已声明）。

### R4 路由链 predict→model_for→skill_for

**论文原文**：`plan.md:23` §2.1 逐字 *"Before each execution step, the small model predicts the upcoming step's subtask … The router then selects the assigned model, appends only the skill text matching the predicted subtask and selected model to its input, and invokes it to generate the response."*。
**代码**：`router.py:67-71` `subtask=predict → model=strategy.model_for → skill=knowledge.skill_for`。
**结论**：**都不偏离**。

### R5 未知子任务兜底到大模型

**论文原文**：`notes`/`plan` **均无**「未知子任务回落到大模型」的逐字引文；论文只说 *"selects the assigned model"*。
**代码**：`models.py:99-101` `model_for` 默认 `MODEL_LARGE`；`models.py:31` `DEFAULT_SUBTASK="general"`。
**结论**：**论文未规定=实现选择**。REVIEW 标注「安全默认」是恰当的，但应明确这是代码侧的安全兜底，**非论文明文规则**。

### R6 Stage④ 帕累托 + 被支配作负例

**论文原文**：`notes:4` *"被支配路由作负例"*；`plan.md:35` §2.1 *"非支配者成帕累托种群 P、被支配者入 archive A 作负例（后续轮不重提议）"*。
**代码**：`evolution.py:189-204` `pareto_select` 返回（前沿, 负例）；`evolution.py:282-286` 负例入 `avoid`。
**结论**：**都不偏离**（机制逐字保留）。

### R7 G=6 / N=4

**论文原文**：`notes:4` *"G=6 轮每轮四阶段"*、*"并行生成 N=4 个模型分配候选"*（notes 转述）；`plan.md:55` 标「notes + §3.1」。
**代码**：`evolution.py:40-42` `N_CANDIDATES=4`、`N_ROUNDS=6`。
**结论**：**都不偏离**（notes/plan/代码一致）；**但无独立 dump、G/N 无逐字引文，无法二次核实**，仅按 notes 转述接受。

### R8 成本口径（纯货币 $/token，含路由+skill）

**论文原文**：`notes:6` §3.1 逐字 *"Costs are reported in USD using the official DeepSeek-V4.1-Flash input and output prices. … Costs include all test-time LLM calls and tokens, including subtask routing and skill context."*。
**代码**：`cost.py:62-81` `route_cost_usd` = 执行调用（含 `skill_tokens`）+ 小模型路由调用。
**结论**：**都不偏离**（含路由+skill 上下文逐字保留）。

### R9 1:30 参考比

**论文原文**：`notes:6` §3.1 逐字 *"a fixed 1:30 reference ratio informed by GPU-hour measurements on H200"*。
**代码**：`cost.py:29` `SMALL_RATIO=1.0/30.0`。
**结论**：**都不偏离**。

### R10 质量口径

**论文原文**：`notes:5` §3.1 逐字 *"We report task success rate (%) on all benchmarks except WebShop, where we use reward (0–1)."*。
**代码**：`evolution.py:185` `quality = total_ok / total_steps`（成功率）。
**结论**：**都不偏离**。

### R11 延迟未定义

**论文原文**：`notes:7` *"延迟定义：论文未明确定义（全文为性能-成本二元框架，无端到端延迟/TTFT）"*。
**代码**：无 latency 字段/模块（`README.md:71-72/126` 如实标注）。
**结论**：**都不偏离**。

### R12 大模型官方价 $0.30/$1.20（本组唯一文档层存疑）

**论文原文**：`notes:6` §3.1 逐字只给 *"official DeepSeek-V4.1-Flash input and output prices"*（**无具体美元数字**）；`notes:10` 存疑项明言 *"小模型成本为 1:30 固定参考比（附录 C 估算）非官方价"*（即「附录 C」指 1:30 估算，非大模型单价）。
**文档**：`plan.md:40` 写 *"大模型官方价 $0.30/M 输入、$1.20/M 输出（附录 C）"*；`REVIEW.md:44` 建议 *"注入真实 DeepSeek-V4.1-Flash 官方价（$0.30/$1.20）"*。
**代码**：`cost.py:25-26` 占位价 `$1.00/$2.00`，docstring（`cost.py:10-11`）明言 *"笔记未给出 DeepSeek-V4.1-Flash 的具体美元单价"*。
**结论**：**文档偏离论文 / 无法判定**。`plan.md:40` 与 `REVIEW.md:44` 的 `$0.30/$1.20` 无法在可用原文（notes 逐字引文）中溯源；且 `plan.md` 把该单价归因到「附录 C」，与 notes 把「附录 C」归因到「1:30 估算」**冲突**。`$0.30/$1.20` 是其它论文笔记里 DeepSeek 系的常见价（如 `notes/2611.33402-Partial-Routing.md:6`），疑似 plan 作者外插并套到「附录 C」。代码侧（占位价 + 诚实声明「笔记未给数字」）与 notes 一致，**代码无偏离**。因无独立 raw dump 核附录 C，最终归为「无法判定：原文未给（附录 C 未 dump）」；若附录 C 确含该价，则 plan 正确、代码占位价属「论文未规定=实现选择」。

### R13–R15 降级项（fidelity 边界，README §六逐项声明）

- **R13** Stage① Codex 无监督挖掘 → `RuleBasedSubtaskMiner`（`mining.py:27-86`，判别性关键词 in_frac−out_frac）：**论文未规定=实现选择**（离线替身）。
- **R13b** Stage② Codex 并行提议 N=4 → `generate_routing_candidates` 全大/全小/贪心/贪心+扰动（`evolution.py:76-113`）：**论文未规定=实现选择**。
- **R13c** Stage③ Codex 诊断生成 skill → `evolve_skills` 模板化 + `boost=SKILL_BOOST=0.05`（`evolution.py:116-162`、`synthetic.py:74`）：**论文未规定=实现选择**（合成收益，非真实质量提升）。
- **R14** 真实轨迹 → `make_synthetic_traces`（`synthetic.py:38-69/118`，6 子任务×难度参数→合成成功位）：**论文未规定=实现选择**。
- **R15** skill 收益显式合成参数 `boost=0.05`：同 R13c，**论文未规定=实现选择**。

### R16 gap #2 子任务识别无跨轮修订

**论文原文**：`plan.md:32` *"第 2 轮起 retain/split/merge 更新"*（notes/plan 转述，无逐字引文）。
**代码**：`evolution.py:249` `miner.mine(...)` 在 `for generation in range(g)`（`evolution.py:259`）**循环外**调用一次；`evolve_skills`（`evolution.py:252`）同样循环外。
**结论**：**都不偏离**（REVIEW gap #2 的描述「mine 只在循环外调用一次、不做跨轮修订」属实，`evolution.py:249/252` 命中）；这是对论文跨轮语义的结构降级，属「论文未规定=实现选择」范畴（离线确定性下等价，README 已声明）。

## 三、终核总评

RSI-Router 的 REVIEW 结论**整体忠实**：模型对、前 3 步历史、小模型当路由器、predict→model→skill、帕累托+负例、成本口径（含路由+skill 上下文）、1:30、质量口径、延迟未定义——均能在 notes 逐字引文（§3.1 质量/成本）与 plan.md 逐字引文（§1/§2/§2.1/§3.1）溯源，无编造。

**需纠正/补充两点**：
1. **R5**（未知子任务兜底大模型）REVIEW 标「一致（安全默认）」——应明确为**论文未规定=实现选择**（论文无此明文，是代码侧安全兜底）。
2. **R12**（$0.30/$1.20 官方价）`plan.md:40` 与 `REVIEW.md:44` 引用的具体美元数字**无法在 notes 逐字原文中溯源**，且 `plan.md` 把它归因到「附录 C」与 notes 把「附录 C」归因到「1:30 估算」冲突——归为**文档偏离论文/无法判定**（无独立 dump 核附录 C）；代码侧占位价 + 诚实声明正确，无偏离。

其余 5 处降级项（R13–R15）与 gap（R16）均为「论文未规定=实现选择」的显式离线降级，非伪造，REVIEW 与 README §六 已逐项声明，结论成立。
