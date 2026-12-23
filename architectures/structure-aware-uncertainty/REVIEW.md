# Structure-Aware-Uncertainty 架构审视 REVIEW.md（据论文 · 据代码）

> 本文件为 issue #87 组④「structure-aware-uncertainty / hybridinfer / feasibility-condition」的第 3 步产出：逐项对照 `plan.md`/`views.md`（据论文）与 `implementations/structure-aware-uncertainty/`（据代码）。
> **本轮只列 gap、不改代码。** 结论 = 符合 / 部分符合 / 不符合；每条给证据（`文件:行号/函数`）+ 建议。
> 论文正文的复现包是匿名 4open.science 仓库（需登录/评审 token），本环境**未能接入**，故本目录是「算法逐式重实现的本地参考实现」，不做论文实验复跑（`README.md:11-32`）。

## 总评

**结论：部分符合（算法/公式层一致；信号与数据层合成降级）。** 论文的**算法成分**（三阶段管线：token Shannon 熵 → 行级 upper-quantile → AST(type×depth×rdepth) 分舱；29 特征；LR+RF 组合预测器；无监督分位数对齐；风险阈值端/云路由）**全部按论文口径逐式实现**；但 token 熵来自合成数据、训练/评测用确定性合成模板、云端 GLM-5.3 未接真机、复现包未能接入，故产出的 ROC-AUC/precision/Gap Recovery 与论文数值**不可直接比较**（README §七已诚实标注）。

## 符合项（算法/公式一致）

| 论文成分 | 证据 | 判定 |
|---|---|---|
| 式(1) 逐 token Shannon 熵 `H_t=−Σ_v p_t(v) ln p_t(v)`（全词表、自然对数） | `shannon_entropy`(`entropy.py:15`，`−Σ q·ln q`，先归一化) | ✅ 一致 |
| 式(2) 行级 upper-quantile 聚合（Mean/P50/P75/P90/P95/Max） | `_line_metrics`(`structure.py:174-183`) + `LineRecord` 6 度量(`structure.py:39-44`) | ✅ 一致 |
| 式(3) AST 结构 (type × depth × reverse depth) | `analyze`(`structure.py:186`)：`reverse_depth=depth_max−depth`(`structure.py:215`)；`cell_key`(`structure.py:55-57`) | ✅ 一致 |
| Table I 11 类语句 + depth/rdepth 分箱 0..4+ | `STATEMENT_TYPES`(`taxonomy.py:18-31`)、`MAX_DEPTH_BIN=4`(34)、`depth_bin`(37) | ✅ 一致 |
| 29 特征 = 8 全局 + 9 cell 分位 + 12 轴向（§IV-C/Fig 6/Table VIII） | `global_features`(8)、`cell_features`(9)、`axis_features`(12)、`FEATURE_NAMES`(`features.py:158-174`)、`compute`(177) | ✅ 一致 |
| per-model LR + RF 取平均（"Combined"，§IV-C） | `CombinedRisk`(`predict.py:259`) 平均 `LogisticRisk`+`RandomForestRisk`(`predict.py:263-283`) | ✅ 一致 |
| 无监督分位数对齐（RQ4） | `Alignment.align`(`align.py:48`)：`q=ecdf(agent_ref,x)` → `quantile(func_ref,q)` | ✅ 一致 |
| 风险阈值 10%/25%/50% 分位路由 | `select_threshold`(`align.py:67`)：`quantile(risks, 1−fraction)`；`route`：`risk>threshold→cloud`(`router.py:44-48`) | ✅ 一致 |
| cost = cloud API calls + tokens（算力口径，非货币） | demo 只汇总 `cloud_call_share`(`router.py:54`) 与 `token_share`(`offline.py:82-86`)，无任何 $ 定价 | ✅ 一致 |
| 延迟 (C) 缺失·未定义 | 全包无 latency 字段/轴（README §三） | ✅ 一致（如实反映） |

## 降级项 / 未接入项（fidelity 边界，README §〇/§七 已标注）

| 论文 | 实现替代 / 状态 | 证据 |
|---|---|---|
| 匿名 4open.science 复现包 | **未能接入**（需登录/评审 token，无公开下载路径） | `README.md:11-32` |
| 真实 LLM 全词表逐 token 概率 | `ScoredProgram.line_entropies` 由调用方/合成注入 | `synthetic.py:47/227-245` |
| 7 LLM × 3 benchmark × 16,735 程序 | `make_function_programs`/`make_agent_patches`/`make_eval_patches`（6 函数 + 4 patch 模板确定性合成） | `synthetic.py:64/181/277/285/293` |
| sklearn LR/RF | stdlib 重写：`LogisticRisk`(GD) + `RandomForestRisk`(Gini CART)（按用户约束保持纯 Python 离线、不回改 sklearn；README §七声明为有意 fidelity 降级） | `predict.py:59/122` |
| 云端 GLM-5.3 | 无（仅 `endpoint="cloud"` 标记） | `router.py:19` |
| comment 深度 | tokenize 识别 comment + 「最近前驱语句深度」启发式 | `structure.py:109-122/160-162` |

## gap / 偏差 / 风险

1. **概率标签/训练信号非真实**：熵与正确标签均为合成（`synthetic.py:227-245` 按 statement type 基线 + bug 行 `RISK_SPIKE` 注入），预测器学到的是「合成信号 → bug」映射，非真实 LLM 错误分布。→ 风险：`CombinedRisk` 的结构与论文一致，但数值与论文 ROC-AUC 0.7065 不可比（README §七已声明）。
2. **无监督对齐的跨尺度假设只在合成数据上验证**：`make_agent_patches` 用 `scale=0.55, offset=-0.12`(`synthetic.py:289`) 人为制造函数级→patch 分布漂移；真实 agent patch 的特征尺度与对齐效果需真实 logprobs 回填验证。
3. **RF/LR 是简化重写**：`LogisticRisk` 全批量 GD(`predict.py:75-85`)、`RandomForestRisk` Gini CART(`predict.py:154-242`) 不声称与 sklearn 逐位一致（README §七）；超参（`lr=0.3/epochs=300`、`n_trees=25`）非论文指定。→ 结论：**按用户约束，保持纯 Python 离线实现，不再改回 sklearn；README §七 已声明为 fidelity 降级。**
4. **comment 深度启发式**（`structure.py:160-162`）：注释不在 AST 中，深度取「最近前驱语句深度」，论文 Table I 未给注释深度的精确定义，属实现选择（README §七）。
5. **成本/质量口径未闭环到 benchmark**：demo 只报 `cloud_call_share`/`token_share`/precision/recall（`offline.py:76-91`），Gap Recovery 的「Routed/Local/Cloud 三档 Pass Rate」需 bench 侧用真实隐藏测试回填（README §三/§四）。

## 建议（本轮不改）

- 接真实信号只需在解码侧取 logprobs 传入 `shannon_entropy`（`entropy.py:15` 纯函数），并实现 `RiskPredictor` 接口接 sklearn/官方模型（`predict.py:31`）——路由/训练代码不变。
- 真实数值回填：需拿到 4open.science 复现包（评审 token）或自备 7 open-weight LLM + benchmark 的逐 token logprobs，用 `analyze→build_cell_stats→compute→CombinedRisk.fit` 复跑 LOBO。
- DeviceRouterBench 应把本算法作为**端-云 coding-agent 路由基线**，并显式区分「cloud-call share / token share（算力口径）」与货币成本，延迟需 bench 侧外部补测（README §四）。

## 修复记录

- **sklearn→stdlib（代码偏离论文·已声明，VERIFY S6/D4/G3）**：按用户约束，**保持纯 Python 离线实现，不再改回 sklearn**；README §七 已将该替代明确定为「有意 fidelity 降级」，不声称与 sklearn 逐位一致。（issue #111）