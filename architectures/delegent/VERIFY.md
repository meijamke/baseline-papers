# Delegent 终核 VERIFY.md（以论文原文为唯一事实）

> 终核工单 #95 组③。本文件**以论文原文为唯一事实**，逐项复核上一轮 `REVIEW.md` 的审视结论。
> **本组无独立 raw dump**（`raw/` 无 `2611.33098` 全文），按工单要求「回 notes 的原文逐字引用核实」：论文事实来源 = `notes/2611.33098-Delegent.md` 的**逐字引用**（§1/§3/§4/§7 成本/质量/延迟/disclaimer）＋ `plan.md`/`views.md` 中标注了章节号的**逐字引用**。Delegent 属「接入官方实现」（`castorini/delegent`），本地契约层 `contract.py` 逐行移植官方 `ledger.py`/`relay.py`。
> 只写本 `VERIFY.md`；不改 `REVIEW.md`/`plan.md`/`views.md`/`code-4plus1.md`/实现代码/共享汇总（文件隔离）。

## 一、汇总表

| # | 争议点（REVIEW 原结论） | REVIEW 原判定 | 终核归类 | 结论 |
|---|---|---|---|---|
| D1 | cost 式 $2·T_unc + $0.10·T_cached + $10·T_out（$/百万 token） | ✅ 一致 | 都不偏离 | 符合（逐字在） |
| D2 | 「By cost, we mean what the frontier model is charged」只对 frontier 计费 | ✅ 一致 | 都不偏离 | 符合（逐字在） |
| D3 | 按角色路由 §2 | ✅ 一致（逐行移植官方 Relay.role） | 都不偏离 | 符合（逐字在） |
| D4 | prompt caching 记账（cached 是 input 子集） | ✅ 一致 | 都不偏离 | 符合 |
| D5 | latency = wall-clock、独立报告、不进成本 | ✅ 一致 | 都不偏离 | 符合（逐字在） |
| D6 | 质量二值任务成功率（编码隐藏测试/搜索 judge） | ✅ 一致（口径） | 都不偏离 | 符合（逐字在） |
| D7 | SLM 成本只编码定价、搜索未量化（§7） | ✅ 一致（诚实标注） | 都不偏离 | 符合（逐字在） |
| D8 | 「无 router、无训练、两模型自由替换」 | ✅ 一致 | 都不偏离 | 符合（逐字在） |
| D9 | 降级项：真实 frontier/SLM → scripted 替身 | 降级 | 论文未规定=实现选择（离线 demo） | 属实，非伪造 |
| D10 | 降级项：编码 `delegent claude` 未实测 | 降级（未实测） | 无法判定（环境缺 Claude Code，非论文偏离） | 属实 |
| D11 | 降级项：真实 vLLM/API 端到端未实测 | 降级（未实测） | 无法判定（环境缺 GPU/API） | 属实 |
| D12 | gap #1 真实端到端未实测（67%/59% 降幅不可得） | gap | 无法判定（需 GPU+vLLM+API 回填） | 属实 |
| D13 | gap #2 委派「什么」由 frontier 自主判断、不可离线复现 | gap | 都不偏离（harness 本质，非缺陷） | 属实 |
| D14 | gap #4 SLM 成本口径显式留白（缺价抛 KeyError） | gap | 都不偏离（有意防错价，§7 原文在） | 属实 |

## 二、逐项展开

### D1 成本式

**论文原文**：`notes:6` §1/§3 逐字 *"cost = $2·T_in^uncached + $0.10·T_in^cached + $10·T_out"*（T 为百万 token，output 含 reasoning tokens，GPT-6.1-Sol OpenAI API 定价）。
**代码**：`contract.py:30` `DEFAULT_PRICES={"gpt-6.1-sol":(2.0,0.10,10.0)}`；`contract.py:60-62` `uncached*p[0] + cached*p[1] + output*p[2] / 1e6`。
**结论**：**都不偏离**（逐字命中）。

### D2 只对 frontier 计费

**论文原文**：`notes:6` §1 逐字 *"By cost, we mean what the frontier model is charged, with prompt caching taken into account."*。
**代码**：`contract.py:66-69` `frontier_cost` = `cost(rows, prices, role='frontier')`，只对 `role=="frontier"` 行计费。
**结论**：**都不偏离**。

### D3 按角色路由

**论文原文**：`plan.md:19` §2 逐字 *"routes each call according to the model that the call names. Calls from the main loop go to the frontier model, and calls from the subagents and the auxiliary model go to the SLM."*。
**代码**：`contract.py:113-127` `role`：launcher 模式 `frontier if model==frontier_model else slm`；attached 模式只看 `slm_model`。
**结论**：**都不偏离**（逐行移植官方 `Relay.role`）。

### D4 prompt caching 记账

**论文原文**：§1 *"with prompt caching taken into account"*（成本定义的一部分）。
**代码**：`contract.py:87-107` `normalize_usage`：`cached_input_tokens` 是 `input_tokens` 子集；Anthropic `cache_read_input_tokens` 计入。
**结论**：**都不偏离**。

### D5 latency 独立轴

**论文原文**：`notes:8` §3 逐字 *"Latency is wall-clock time per task."*；§4/§7 *"Delegation adds latency…"*（delegation 变慢，是副作用不是成本）。
**代码**：`adapter.py:92` `wall_clock_seconds = result.get("seconds")` 只透传；`contract.py` 成本函数**无 time 项**。
**结论**：**都不偏离**。

### D6 质量二值

**论文原文**：`notes:5` §3 逐字 *"A coding task is resolved if the final patch passes the task's hidden tests. A search answer is graded against the gold answer by GPT-6.1-Sol at low effort…"*。
**代码**：`adapter.py:83-84` `quality_label=None`（留 bench 侧用隐藏测试/judge 回填）。
**结论**：**都不偏离**（口径一致；数值需 bench 回填，REVIEW 已声明）。

### D7 SLM 成本只编码定价、搜索未量化

**论文原文**：`notes:6` 逐字 *"$0.039 per million input tokens … and $1.25 per million output tokens"*（Chutes API）；`notes:11` 存疑 *"搜索日志无 per-call token 计数，SLM 成本只对编码定价（§7）"*。
**代码**：`contract.py:72-81` `slm_cost` 公式复用 + 缺价抛 `KeyError`；docstring 明言「搜索未量化、价格须调用方提供」。
**结论**：**都不偏离**（诚实标注，与 §7 一致）。

### D8 无 router、无训练、可替换

**论文原文**：`views.md:54` §1 逐字 *"No router or model is trained, so either model can be swapped freely"*；`notes:4` *"无 router/模型被训练，两模型可自由替换"*。
**代码**：`contract.py` 无任何 learned/router/阈值/logprob 代码；`role` 只看模型名（`contract.py:113`）。
**结论**：**都不偏离**。

### D9 scripted 替身

**论文原文**：`notes:4` 官方实现 `castorini/delegent`（正文明文）；本地 demo 用 scripted 前端/SLM。
**代码**：`offline.py:36-53` `_ScriptedSLM`、`offline.py:56-73` `_ScriptedFrontier`。
**结论**：**论文未规定=实现选择**（离线 demo 替身，README §六第 5 条已声明「不代表真实准确率/论文数值」）。

### D10–D12 未实测项（端到端）

- **D10** 编码 `delegent claude`（需 Claude Code）：`README.md:64` ❌ 未实测。
- **D11** 真实 vLLM/frontier API：`README.md:62-63` ❌ 未实测。
- **D12** gap #1 真实端到端（67%/59% 成本降幅、no-loss 质量主张）：依赖真实 frontier+vLLM 在 SWE-bench/DeepSWE/BrowseComp-Plus 上运行。
**结论**：均为**无法判定（环境缺 GPU/API/Claude Code，非论文偏离）**。REVIEW 总评「符合（契约/口径层）；部分符合（端到端整体）」成立。

### D13 gap #2 委派「什么」不可离线复现

**论文原文**：`notes:4` §1 *"the frontier model always leads the execution and delegates easy subtasks to the SLM"*（委派决策由 frontier 自主）。
**代码**：`contract.py:113` 端/云指派确定性按角色；「委派哪个 subtask」由 frontier 模型自主（不可离线）。
**结论**：**都不偏离**（这是 harness 本质，不是缺陷；REVIEW 正确指出其「非模型级路由器」定位）。

### D14 gap #4 SLM 成本口径显式留白

**论文原文**：`notes:11` §7 *"The SLM is not free"*（搜索未量化）。
**代码**：`contract.py:59/81` 缺价抛 `KeyError`（防静默错价）。
**结论**：**都不偏离**（有意防错价，与 §7 一致，非缺陷）。

## 三、终核总评

Delegent 的 REVIEW 结论**忠实**：成本式（$2/$0.10/$10）、「By cost…frontier charged」、按角色路由、prompt caching、latency 独立轴、质量二值、SLM 只编码定价、「无 router/训练/可替换」——全部能在 notes 逐字引文（§1/§3/§4/§7）溯源，且本地契约层 `contract.py` 逐行命中（`DEFAULT_PRICES`/`cost`/`role`/`normalize_usage`/`frontier_cost`/`slm_cost`），**无文档或代码对论文的偏离**。

未实测项（D10–D12）属「无法判定（环境缺 GPU/API/Claude Code）」，不构成论文偏离；REVIEW 已诚实标注并将归因为「platform/environment 限制，非 Delegent 代码缺陷」（Windows `test_install_with_search` 失败=官方 README 明言 *"Delegent runs on Linux and macOS"*，`README.md:23-28`），结论成立。

综上：本组三篇中，Delegent 是**唯一完全无偏离**的一篇（契约/口径层 100% 与论文逐字一致；端到端数值因环境未实测而「无法判定」，诚实留白）。