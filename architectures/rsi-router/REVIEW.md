# RSI-Router 架构审视 REVIEW.md（据论文 · 据代码）

> 本文件为 issue #86 组③「pace / rsi-router / delegent」的第 3 步产出：逐项对照 `plan.md`/`views.md`（据论文）与 `implementations/rsi-router/`（据代码）。
> **本轮只列 gap、不改代码。** 结论 = 符合 / 部分符合 / 不符合；每条给证据（`文件:行号/函数`）+ 建议。
> 论文无公开代码/权重（`notes/2609.34712-RSI-Router.md` 诚实标注），故本实现为**论文复现**（结构复现），非接入官方。

## 总评

**结论：部分符合。** 论文的「递归自改进四阶段演化 → 质量×成本帕累托（被支配作负例）→ 前 3 步历史预测子任务选模型拼 skill」这一算法结构与工单的可注入接口均按论文口径实现；但演化的核心驱动（Codex proposal agent 的 LLM 挖掘/提议/诊断/生成）离线不可得，被**确定性规则 + 合成数据**显式替代——这是 README §6 fidelity 表逐项声明的降级，非伪造。

## 符合项（算法/口径一致）

| 论文成分 | 证据 | 判定 |
|---|---|---|
| 大/小模型对 L=S DeepSeek-V4.1-Flash / Qwen3.5-9B | `models.py:19-20` `LARGE_MODEL_ID`/`SMALL_MODEL_ID` | ✅ 一致 |
| 推理依前 3 步历史预测子任务（§3.1 K=3） | `models.py:28` `HISTORY_STEPS = 3`；`router.py:40` `history[-HISTORY_STEPS:]` | ✅ 一致 |
| 小模型当路由器（§2 推理时） | `router.py:25-31` `SubtaskPredictor` 注入接口 | ✅ 一致（结构） |
| 路由 = 预测子任务→选模型→拼 skill（§2.1） | `router.py:67-71` `predict → model_for → skill_for` | ✅ 一致 |
| 未知子任务兜底到大模型 | `models.py:99-101` `model_for` 默认 `MODEL_LARGE` | 论文未规定=实现选择（代码侧安全兜底） |
| Stage ④ 帕累托 + 被支配作负例（§2.1） | `evolution.py:189-204` `pareto_select` 返回（前沿, 负例）；`evolution.py:282-286` 负例入 `avoid` | ✅ 逐字一致 |
| 演化轮数/候选数 G=6 / N=4（notes/§2.2） | `evolution.py:40-42` `N_CANDIDATES=4`、`N_ROUNDS=6` | ✅ 一致 |
| 成本 = 纯货币 $/token，含路由 + skill 上下文（§3.1） | `cost.py:62-81` `route_cost_usd`（执行调用含 skill token + 小模型路由调用） | ✅ 逐字一致 |
| 小模型 1:30 固定参考比 | `cost.py:29` `SMALL_RATIO = 1.0 / 30.0` | ✅ 一致 |
| 质量 = 成功率/reward 0–1 | `evolution.py:185` `quality = total_ok / total_steps` | ✅ 一致 |
| 延迟未定义 → 未实现独立延迟轴 | 无 latency 字段/模块（README §3/§6） | ✅ 如实反映 |

## 降级项（fidelity 边界，README §6 已标注）

| 论文 | 实现替代 | 证据 |
|---|---|---|
| 真实 agentic benchmark 轨迹 | `make_synthetic_traces`：6 子任务 × 难度参数 → 合成成功位 | `synthetic.py:38-69/118` |
| Stage ① Codex 无监督挖掘 | `RuleBasedSubtaskMiner`：按合成标签分组 + 判别性关键词（in_frac−out_frac） | `mining.py:27-86` |
| Stage ② Codex 并行提议 N=4 | `generate_routing_candidates`：全大/全小/贪心/贪心+扰动 | `evolution.py:76-113` |
| Stage ③ Codex 诊断失败/冗余生成 skill | `evolve_skills`：模板化文本 + 合成 `boost=0.05` | `evolution.py:116-162`；`synthetic.py:74` |
| 推理路由器 = Qwen3.5-9B | `RuleBasedSubtaskPredictor`（规则打分 argmax） | `router.py:34-52` |
| 官方 DeepSeek 价 + 1:30 | 占位价 $1.00/$2.00 per 1M token（可注入） | `cost.py:25-26` |

## gap / 偏差 / 风险

1. **演化不是「真实 LLM 演化」**：论文的挖掘/提议/skill 生成由 Codex 从真实轨迹与反馈产出；离线用确定性规则（按合成标签分组、判别性关键词、贪心+扰动）替代。→ 结构对（四阶段 + 帕累托 + 负例全保留），但「子任务语义」「skill 功效」无真实 LLM 语义，**产出的成功率/成本/帕累托前沿不可与论文数值比较**（README §6 明言）。
2. **子任务识别是无监督性降级**：论文 Stage ① 是 proposal agent 无监督地「定义 + 聚类」子任务再派生识别规则，且第 2 轮起 retain/split/merge 更新；实现按**合成标签**分组、**不做跨轮修订**（`mining.py` 每一轮 `evolve_router` 里 `mine` 只在循环外调用一次，`evolution.py:249`）。→ 建议：追加「子任务 split/merge + 重放校验」的显式 hook 以贴近论文跨轮语义。风险：识别规则强依赖于目录关键词（`synthetic.py:38`），接真实轨迹时规则式挖掘不具备可迁移性。
3. **skill 的收益是显式合成参数**（`evolution.py:146/159` `boost=SKILL_BOOST=0.05`）：论文的 skill 带来**经验性**质量提升、且只影响被指派子任务的执行；实现用固定 +0.05 成功概率模拟，且 `score_strategy`（`evolution.py:178-184`）对每个子任务都注入其（子任务,模型）skill。→ 风险：ablation（论文 §3.3「去掉 skill」）在本实现中只能近似模拟，无法复现论文「skill 在 SWE-bench/Terminal-Bench 上反而提升性能」的发现。
4. **策略候选无真实多样性**（`evolution.py:101-113`）：全大/全小/贪心 + 贪心扰动是启发式，非论文「proposal agent 依据历史路由的指派/定义/训练+验证性能与成本探索替代指派」。→ 建议：若要贴近论文，替换为可注入 `CandidateProposer` 接口（接真实 LLM）。
5. **成本单价是占位价**（`cost.py:25-26`）：`notes` §3.1 只给了「官方价 + 1:30」口径、未给具体美元数字（$0.30/$1.20 无法溯源），故 `$1.00/$2.00` 是文档化占位，`cost.py:10-11` docstring 已诚实声明「笔记未给出具体美元单价」。→ 建议：**保留代码占位价 + 诚实声明**；如需与论文数值对齐，应先核实 DeepSeek-V4.1-Flash 官方价原文，再经 `Pricing`（`cost.py:36`）注入覆盖。

## 建议（本轮不改）

- 接真实 `SubtaskPredictor`（`router.py:25` 接口已就位）与真实 `Pricing`（`cost.py:36`）即可还原推理与成本数值；演化侧需换 LLM 驱动的 proposer/miner/skill-generator（或注入真实轨迹 + 真实演化 agent）才能复现论文数值。
- 本实现可作为 DeviceRouterBench 的**结构演示基线**（验证四阶段演化管线 + 质量×成本帕累托 + 可复现性），数值上与论文不可比。

## 修复记录

- **R12**（`plan.md:40` / 本文件 gap #5）：`$0.30/$1.20` 官方单价无法在 notes §3.1 逐字原文中溯源（论文只给「官方输入/输出价」口径、未给具体美元数字，且「附录 C」在 notes 指 1:30 估算而非大模型单价）。已改写为「无法溯源，保留代码占位价 + 诚实声明」，并同步 `notes/2609.34712-RSI-Router.md` 存疑项。
- **R5**（符合项表）：未知子任务兜底到大模型由「✅ 一致（安全默认）」更正为「论文未规定=实现选择（代码侧安全兜底）」——论文无此明文，属代码侧安全兜底。