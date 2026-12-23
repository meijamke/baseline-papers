# Hybrid-LLM 实现审视（REVIEW）— 实现是否符合架构方案

> 据 `plan.md`（论文）/`views.md`（架构方案）逐项对照 `implementations/hybrid-llm/` 代码。
> 结论 = 符合 / 部分符合 / 不符合；每条给证据（`文件:行号/函数`）+ 建议。本轮只列 gap、不改代码。
> 测试实测（2026-12-23）：hybrid-llm **20 passed**。

## 结论

**部分符合。** 三种训练标签（确定式/概率式/数据变换）、`score>τ→small` 路由规则、cost advantage 占比口径、BCE 训练均按论文实现；输入信号（DeBERTa / BART score / MixInstruct）用可注入接口 + 合成数据显式降级，**无伪造**。

## 符合项（据论文一致）

| 论文成分 | 证据 | 判定 |
|---|---|---|
| 确定标签（无号行内公式）`1[q(S)≥q(L)]` | `labels.py:41 deterministic_labels` | ✅ 一致 |
| 概率标签样本均值（无号行内公式）`E[1[q(S)≥q(L)]]` | `labels.py:71 probabilistic_labels` | ✅ 一致 |
| 变换标签 `y^trans(t) = Pr[q(S)>q(L)−t]`（无号行内公式） | `labels.py:79 transformed_labels` | ✅ 一致 |
| 式(3) `t*` 网格搜索（spread 目标） | `labels.py:110 select_transform_threshold`、`labels.py:90-100` | ✅ 一致 |
| 式(1)/(2)/(4) BCE 训练 | `router.py:54 fit`（全批量 BCE 梯度，`router.py:74-85`） | ✅ 一致 |
| 路由 `score > τ → small`（§4.5） | `routing.py:20-36 route`（`score > threshold`） | ✅ 一致 |
| cost advantage = 路由到小模型占比（§2.3） | `routing.py:108 cost_advantage = n_small/n` | ✅ 一致 |

## 降级项（fidelity 边界，README 第六节已标注）

| 论文 | 实现替代 | 证据 |
|---|---|---|
| DeBERTa-v3-large（§4.1，300M） | `HashingNgramFeatures` 字符 n-gram 哈希嵌入 | `features.py:26` |
| BART score `q(z)`（§2.3） | `SyntheticQualityScorer` 词法代理（char/token Jaccard） | `quality.py:45` |
| MixInstruct 训练数据 | `make_synthetic_data`（难度相关响应破坏） | `synthetic.py:74` |

## gap / 偏差 / 风险

1. **概率标签退化**：`SyntheticQualityScorer.quality`（`quality.py:70`）是确定性函数，因此式(2) 的「多采样软标签」在默认路径下退化为确定标签；多采样语义只由 `labels.py:24-38` 的嵌套序列 API 支持、未被合成数据实际触发。→ 风险：`probabilistic_labels` 分支缺少端到端测试覆盖。
2. **式(3)/(4) 变换标签训练链路无端到端 demo/测试**：`select_transform_threshold`（`labels.py:110`）已实现，但 README demo 只用 `deterministic_labels`。→ 建议：补一条 `transformed_labels → select_transform_threshold → fit` 端到端用例。
3. **训练为全批量 GD（`lr=0.5, epochs=300`）**（`router.py:59-60`）：论文未指定优化器，属实现选择；数值与论文不可比（README 第六节已声明）。
4. **cost advantage 无量纲占比**：与论文忠实一致（§2.3），但缺少货币/物理量等价，`Endpoint.cost_per_token`/`seconds_per_step`（`models.py:27-28`）仅报告、不进决策。

## 建议（本轮不改）

- 补概率标签/变换标签的端到端测试。
- 接真实 `FeatureExtractor`（`features.py:16`）/`QualityScorer`（`quality.py:16`）即可还原精度，路由/训练代码不变。