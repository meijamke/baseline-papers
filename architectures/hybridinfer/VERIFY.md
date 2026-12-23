# HybridInfer 终核 VERIFY.md（以论文原文为唯一事实）

> 终核工单 #96 组④。本文件**以论文原文为唯一事实**，逐项复核上一轮 `REVIEW.md` 的审视结论。
> **本组无独立 raw dump**（`raw/` 无 `2609.30270` 全文，仓库从未下载该 dump），按工单要求「回 notes 的原文逐字引用核实」：论文事实来源 = `notes/2609.30270-HybridInfer.md` 的逐字引用/转述 ＋ `plan.md`/`views.md` 标注章节的逐字引用。凡仅见于 notes **转述**、无逐字引文的数字（6303/17991/28522ms、0.0053/0/0、C7 0.0017/19124ms、128/60/n=87），明确标注「无独立 dump，无法二次核实」。
> 只写本 `VERIFY.md`；不改 `REVIEW.md`/`plan.md`/`views.md`/`code-4plus1.md`/实现代码/共享汇总（文件隔离）。

## 一、汇总表

| # | 争议点（REVIEW 原结论） | REVIEW 原判定 | 终核归类 | 结论 |
|---|---|---|---|---|
| H1 | 状态 = 热裕量 5 档 × 复杂度 3 箱 = 15 | ✅ 一致 | 都不偏离 | 符合（notes 转述） |
| H2 | 复杂度 = word_count+20·multiStepFlag，阈值 30/70 | ✅ 一致 | 都不偏离 | 符合（notes 转述） |
| H3 | 动作 = 3 tier（on-device/edge/cloud） | ✅ 一致 | 都不偏离 | 符合（notes 转述） |
| H4 | 奖励五元式 r = w_q·q − w_l·ℓ − w_c·c − w_t·p + b_local·1[a=on-device] | ✅ 一致（结构） | 都不偏离（结构） | 符合（notes 逐字公式） |
| H5 | 离线表格 Q-learning（15×3，批量更新） | ✅ 一致 | 都不偏离 | 符合（算法结构） |
| H6 | 贪心路由 argmax Q → tier | ✅ 一致 | 都不偏离 | 符合 |
| H7 | 128 转移离线训练 | ✅ 一致 | 都不偏离（**无法二次核实**） | notes 转述，无逐字引文 |
| H8 | 核心洞见：无 b_local 退化全 offload | ✅ 一致 | 都不偏离 | 符合（notes 转述，demo 消融验证） |
| H9 | 质量 = BERTScore-F1 (roberta-large)，gold=Claude Opus 4.8 | ✅ 一致 | 都不偏离（**无法二次核实**） | notes 转述 |
| H10 | 成本 = USD/query（cloud 0.0053±0.0005 等） | ✅ 一致 | 都不偏离（**无法二次核实**） | notes 转述 |
| H11 | 延迟 = 总延迟 ms + TTFT（6303/17991/28522ms 等） | ✅ 一致 | 都不偏离（**无法二次核实**） | notes 转述 |
| H12 | 官方代码 SimranKoul2026/HybridInfer 404 | 404（如实） | 都不偏离 | 属实（README 记录） |
| H13 | 权重 w_q/w_l/w_c/w_t/b_local + c 归一化公式论文未给 | 降级 | 论文未规定=实现选择（c 归一化 notes 明言未给；权重数值无逐字引文→无法二次核实） | 属实 |
| H14 | 质量逐 tier 数值笔记未给 → 占位 | 降级 | 论文未规定=实现选择 | 属实 |
| H15 | 热惩罚 p 表达式论文未逐字给 | 降级 | 论文未规定=实现选择 | 属实 |
| H16 | 真实部署轨迹 → 合成转移 | 降级 | 论文未规定=实现选择（离线替身） | 属实 |
| H17 | TTFT 未单独建模（只用总延迟） | gap | 代码偏离论文（论文报 TTFT+总延迟）· 已声明 | 属实，非伪造 |
| H18 | 单作者预印本存疑点（样本极小/工具链绑定） | 如实保留 | 都不偏离 | 属实（notes 存疑项） |

## 二、逐项展开

### H1–H3 状态空间 / 复杂度 / 动作

**论文事实**：`notes/2609.30270-HybridInfer.md:4` *"状态=(热裕量 5 档 × 复杂度 3 箱)=15 状态（复杂度=word_count+20·multiStepFlag，30/70 两阈值）；动作=3 tier"*（notes 转述，无独立 dump）。
**代码**：`state.py:14-16` `N_HEADROOM_BINS=5`/`N_COMPLEXITY_BINS=3`/`N_STATES=15`；`state.py:19-20` `COMPLEXITY_THRESHOLDS=(30,70)`/`MULTI_STEP_WEIGHT=20`；`state.py:32-39` `complexity_bin`；`models.py:13-18` `Tier`、`models.py:22` `TIER_ORDER`。
**结论**：**都不偏离**（notes→plan→views→code 四处一致）；「15 状态 / 复杂度公式 / 阈值 30·70 / 3 tier」无独立 dump 无法二次核实，按 notes 转述接受。

### H4 奖励五元式（结构）

**论文事实**：`notes:4` 逐字 *"奖励 r=w_q·q−w_l·ℓ−w_c·c−w_t·p+b_local·1[a=on-device]"*；`signals.py:3-5` 引同一公式。
**代码**：`signals.py:105-128` `compute_reward` 四信号加权 + `b_local` 仅 on-device（`signals.py:126-127`）。
**结论**：**都不偏离**（结构逐字保留）。**权重数值** w_q/w_l/w_c/w_t/b_local 论文未逐字给出（notes:6 只明言「奖励项 c 归一化公式未逐字给出」，权重数值 notes 无记录）→ 实现用文档化默认（`signals.py:94-98`）属**论文未规定=实现选择**；但「权重是否在论文原文有数值」因无 dump **无法二次核实**。

### H5–H6 Q-learning / argmax 路由

**论文事实**：`notes:4` 转述「离线表格 Q-learning」；`plan.md:21` *"离线表格 Q-learning：128 条转移离线训练出 15×3 Q 表；推理时 观测 → 状态 → argmax Q → tier"*。
**代码**：`qlearning.py:20-38` `learn_offline_q`，`qlearning.py:36-37` `Q[s][a] += α(r + γ·max Q[s'][a'] − Q[s][a])`；`router.py:44-48` `max(range(len(row)), key=...)`。
**结论**：**都不偏离**（离线表格 + 批量更新 + 贪心 argmax 逐字保留）。

### H7 128 转移

**论文事实**：`notes:4` 转述 *"128 转移离线训练"*（无逐字引文）。
**代码**：`synthetic.py:33` `N_TRANSITIONS=128`。
**结论**：**都不偏离**（notes/plan/代码一致）；但 **128 无逐字引文、无独立 dump，无法二次核实**，仅按 notes 转述接受。

### H8 核心洞见：无 b_local 退化全 offload

**论文事实**：`notes:4` *"核心洞见：无 b_local 时最优策略退化为全 offload，locality bonus 是热感知路由有意义的必要条件"*。
**代码**：`offline.py:42-50` 消融（`replace(default_reward, b_local=0.0)` 重训 → on-device 状态数 0 vs b_local>0 → 3）。
**结论**：**都不偏离**（demo 消融逐字复现该洞见；README §四示例输出给出 b_local=0→0、b_local>0→3）。

### H9–H11 质量/成本/延迟口径（数值无独立 dump）

**论文事实**（`notes` 转述，无逐字引文、无 dump）：
- H9 `notes:5` *"主指标 BERTScore-F1 (roberta-large)、次指标 ROUGE-L；gold 由 Claude Opus 4.8 生成，210 条"*。
- H10 `notes:6` *"每查询货币成本 USD/query（cloud GPT-4o 0.0053±0.0005；on-device/edge 0.0000；C7 路由 0.0017）"*。
- H11 `notes:7` *"每查询总延迟(ms) + TTFT；cloud 6303ms、edge 17991ms、on-device 28522ms、C7 19124ms"*。

**代码**：`signals.py:51-57` 延迟 `6303.0/17991.0/28522.0`、成本 `0.0053/0.0/0.0`（引 notes 数值）；`models.py:41` 只用总延迟 `latency_ms`；质量占位 `signals.py:47-49`。
**结论**：**都不偏离**（代码忠实转录 notes 数值）；但 **这些具体数字（6303/17991/28522ms、0.0053/0/0、C7 0.0017/19124ms）无逐字引文、无独立 dump，相对论文原文无法二次核实**，仅按 notes 转述接受。

### H12 官方代码 404

**论文事实**：`notes:9` *"声称 https://github.com/SimranKoul2026/HybridInfer 但实测 404"*。
**代码/文档**：`README.md:9-11` 如实记录 404 → 本地重实现。
**结论**：**都不偏离**（如实记录，非编造「可接入」）。

### H13 权重与 c 归一化未给

**论文事实**：`notes:6` *"奖励项 c 归一化（归一化公式未逐字给出，实测单位 USD/query）"*；`notes:10` 存疑项 ⑤ *"奖励 c 归一化公式未给"*。
**代码**：`signals.py:90-103` `RewardConfig` 文档化默认 `w_q=1.0/w_l=0.3/w_c=0.3/w_t=0.4/b_local=0.25` + `latency_ref_ms=30000/cost_ref_usd=0.0053` 缩放。
**结论**：**论文未规定=实现选择**（c 归一化公式 notes 明言未给，实现用文档化参考值缩放，README §六声明）。注意：notes 只明言「c 归一化未给」，**权重 w_q/w_l/w_c/w_t/b_local 的数值是否在论文原文给出，notes 未明言、无 dump 无法二次核实**；REVIEW/README 断言「权重论文未逐字给出」是与公式符号形式一致的合理推断，但严格讲应标「无法二次核实」。

### H14 质量逐 tier 数值占位

**论文事实**：`notes:5` 只给「BERTScore-F1 (roberta-large)」主指标，**未给逐 tier 数值**。
**代码**：`signals.py:47-49` 占位 `(0.94/0.96/0.98, 0.86/0.83/0.79, 0.82/0.70/0.55)` 按 cloud≥edge≥on-device 单调。
**结论**：**论文未规定=实现选择**（占位仅用于结构复现，README §六声明）。

### H15 热惩罚 p 表达式

**论文事实**：notes 无 p 表达式逐字引文；`README.md:122` 声明 *"热惩罚 p 论文未逐字给出 p 表达式"*。
**代码**：`signals.py:79-87` `DefaultThermalPenalty` 文档化（on-device 裕量越低惩罚越大、edge/cloud=0）。
**结论**：**论文未规定=实现选择**（文档化解释，README §六声明「非论文原文」）。

### H16 真实轨迹 → 合成转移

**论文事实**：`notes:10` 存疑项 ③ 样本极小（60 test prompt、128 训练转移、C7 n=87）。
**代码**：`synthetic.py:36-75` `make_synthetic_transitions`（行为策略=均匀随机 + 确定性热漂移，`synthetic.py:64-71`）。
**结论**：**论文未规定=实现选择**（离线替身；真实轨迹不可得因代码 404，README §六声明「仅验证管线与可复现性」）。

### H17 TTFT 未单独建模

**论文事实**：`notes:7` *"每查询总延迟(ms) + TTFT"*（论文延迟含总延迟 + TTFT 两项）。
**代码**：`models.py:41` `TierSignals.latency_ms` 只用总延迟；`README.md:66-67/120` 明言「本实现只用总延迟这一项，TTFT 未单独建模」。
**结论**：**代码偏离论文**（论文延迟口径含 TTFT，代码只用总延迟一项）；但 README §三/§六 已诚实声明，属**已声明降级、非伪造**。

### H18 单作者预印本存疑点

**论文事实**：`notes:10` 存疑项 ①单作者无同行评审 ②日期与编号矛盾 ③样本极小 ④gold 版本号 ⑤c 归一化未给 ⑥工具链绑定。
**代码/文档**：`README.md:130-133` 如实保留六条存疑点。
**结论**：**都不偏离**（如实保留，非粉饰）。

## 三、终核总评

HybridInfer 的 REVIEW 结论**整体忠实、无编造**：15 状态、复杂度公式、3 tier、奖励五元式结构、离线表格 Q-learning、argmax 路由、b_local 消融核心洞见、质量 BERTScore-F1、成本 USD/query、延迟 ms+TTFT、代码 404——均在 notes 与 plan.md 可溯源，代码逐字实现。

**需如实标注三点**：
1. **本组无独立 raw dump**（`raw/` 无 2609.30270），故所有**具体数值**（6303/17991/28522ms、0.0053/0/0、C7 0.0017/19124ms、128 转移、60 test、n=87）**无法相对论文原文二次核实**，仅按 notes 转述接受；代码忠实转录 notes（`signals.py:51-57`、`synthetic.py:33`），相对 notes **都不偏离**。
2. **H13 权重断言需收窄**：notes 只明言「c 归一化公式未给」（notes:6/notes:10 ⑤），**权重 w_q/w_l/w_c/w_t/b_local 数值是否在论文给出，notes 未明言**；REVIEW/README「权重论文未逐字给出」是与符号公式一致的合理推断，但严格讲属「无法二次核实」。实现用文档化默认（`signals.py:94-98`）是**论文未规定=实现选择**，正确。
3. **H17 是唯一「代码偏离论文」点**：论文延迟口径含 TTFT，代码只用总延迟（`models.py:41`）；README §三/§六 已诚实声明，属已声明降级、非伪造。

其余降级项（H14–H16）均为「论文未规定=实现选择」的显式离线替身，REVIEW 与 README §六 已逐项声明，结论成立。**本组无「文档偏离论文」、无隐藏「代码偏离论文」。**