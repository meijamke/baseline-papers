# HybridInfer 架构审视 REVIEW.md（据论文 · 据代码）

> 本文件为 issue #87 组④「structure-aware-uncertainty / hybridinfer / feasibility-condition」的第 3 步产出：逐项对照 `plan.md`/`views.md`（据论文）与 `implementations/hybridinfer/`（据代码）。
> **本轮只列 gap、不改代码。** 结论 = 符合 / 部分符合 / 不符合；每条给证据（`文件:行号/函数`）+ 建议。
> 论文声称代码在 `SimranKoul2026/HybridInfer` 但**实测 404**，故本目录是「论文重实现（本地参考实现）」，不是接入官方实现（`README.md:9-11`）。

## 总评

**结论：部分符合（算法/状态/奖励结构一致；权重与信号逐 tier 数值降级）。** 论文的**算法成分**（15 状态 = 热裕量 5 档 × 复杂度 3 箱；复杂度 `word_count+20·multiStepFlag`、阈值 30/70；动作 3 tier；五元奖励式；离线表格 Q-learning；128 转移；以及「无 b_local 退化为全 offload」的核心洞见）**全部按论文口径逐字实现**；但奖励权重 `w_q/w_l/w_c/w_t/b_local` 与 c 归一化公式论文未给（实现用文档化默认）、质量逐 tier 数值笔记未给（实现用占位）、训练转移为合成、真实三端未接真机，故 Q 值/策略与论文 C7 数值不可比（README §六已诚实标注）。

## 符合项（算法/公式一致）

| 论文成分 | 证据 | 判定 |
|---|---|---|
| 状态 = 热裕量 5 档 × 复杂度 3 箱 = 15 | `N_HEADROOM_BINS=5`/`N_COMPLEXITY_BINS=3`/`N_STATES=15`(`state.py:14-16`) | ✅ 一致 |
| 复杂度 = `word_count + 20·multiStepFlag`、阈值 30/70 | `MULTI_STEP_WEIGHT=20`(`state.py:20`)、`COMPLEXITY_THRESHOLDS=(30,70)`(`state.py:19`)、`complexity_bin`(`state.py:32`) | ✅ 一致 |
| 动作 = 3 tier（on-device/edge/cloud） | `Tier`(`models.py:13-18`)、`TIER_ORDER`(`models.py:22`) | ✅ 一致 |
| 奖励 `r = w_q·q − w_l·ℓ − w_c·c − w_t·p + b_local·1[a=on-device]` | `compute_reward`(`signals.py:105`)：四信号加权 + `b_local` 仅 on-device(`signals.py:126-127`) | ✅ 一致（结构） |
| 离线表格 Q-learning（15×3、批量更新） | `learn_offline_q`(`qlearning.py:20`)：`Q[s][a] += α(r + γ·max Q[s'][a'] − Q[s][a])`(`qlearning.py:36-37`) | ✅ 一致 |
| 贪心路由 `argmax Q → tier` | `route`(`router.py:44-48`) `max(range(len(row)), key=...)` | ✅ 一致 |
| 128 转移离线训练 | `N_TRANSITIONS=128`(`synthetic.py:33`) | ✅ 一致 |
| 核心洞见：无 b_local 退化为全 offload | `offline.py:42-50` 消融（b_local=0 → on-device 状态数为 0） | ✅ 一致 |

## 降级项 / 未接入项（fidelity 边界，README §六 已标注）

| 论文 | 实现替代 / 状态 | 证据 |
|---|---|---|
| 官方代码 `SimranKoul2026/HybridInfer` | **404 不可达** → 本地重实现 | `README.md:9-11` |
| 权重 `w_q/w_l/w_c/w_t/b_local` + c 归一化公式（未逐字给出） | `RewardConfig` 文档化默认（1.0/0.3/0.3/0.4/0.25）＋ ℓ/c 参考值缩放 | `signals.py:90-103` |
| 质量 q = BERTScore-F1（逐 tier 数值笔记未给） | `DefaultSignals` 文档化占位（cloud≥edge≥on-device 单调） | `signals.py:47-49` |
| 延迟/成本实测（6303/17991/28522 ms；0.0053/0/0 USD） | `DefaultSignals` **引论文实测** | `signals.py:51-57` |
| 热惩罚 p 表达式（未逐字给出） | `DefaultThermalPenalty` 文档化（on-device 裕量越低惩罚越大） | `signals.py:79-87` |
| 真实部署轨迹（60 test prompt） | `make_synthetic_transitions`（均匀随机行为策略 + 确定性热漂移） | `synthetic.py:36-75` |

## gap / 偏差 / 风险

1. **奖励权重是文档化默认而非论文值**（`signals.py:90-103`）：论文未逐字给出 `w_q/w_l/w_c/w_t/b_local` 与 c 归一化公式，实现用参考值缩放（`latency_ref_ms=30000`、`cost_ref_usd=0.0053`）。→ 风险：学出的 Q 值绝对尺度与论文不可比，但「复杂度越高越 cloud、热裕量越高越 on-device」的**相对策略结构**可复现。
2. **质量 q 是占位值**（`signals.py:47-49`）：笔记未给逐 tier BERTScore 数值，实现按「cloud≥edge≥on-device」单调填充。→ 风险：奖励中质量项对相对排序的影响需真实 BERTScore-F1 回填才能验证。
3. **合成转移的「决策-回报」因果为简化**：行为策略均匀随机 + 确定性热漂移（`synthetic.py:64-71`），非真实部署轨迹（代码 404 不可得）。→ 风险：仅验证管线结构与可复现性，不能验证真实热感知收益。
4. **TTFT 未单独建模**（README §三）：论文延迟含总延迟 ms + TTFT，实现只用总延迟这一项（`TierSignals.latency_ms`，`models.py:41`）。
5. **单作者独立预印本的存疑点本实现如实保留**（README 末尾）：无同行评审、样本极小（128 训练/60 test/C7 n=87）、on-device 结论绑定 MLC-LLM+Adreno 工具链——不代表算法更普适。

## 建议（本轮不改）

- 接真实信号只需实现 `SignalsProvider` 返回真实 BERTScore-F1/实测延迟/实测成本，并实现 `ThermalPenaltyModel` 接真实热模型（`signals.py:22/29` 接口已就位）——路由/训练代码不变。
- 若需对齐论文数值，需拿到官方实现或论文补充材料中的 `w_q/w_l/w_c/w_t/b_local` 与 c 归一化公式后回填 `RewardConfig`。
- DeviceRouterBench 应把 HybridInfer 作为**端边云三层热感知 Q 路由基线**（质量×延迟×成本三维齐全），并注明其样本极小、代码 404、单作者预印本的置信度边界（README §三/§六）。