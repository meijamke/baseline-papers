# ConsRoute REVIEW.md — 架构审视（论文侧 + 代码侧 + 实现符合度）

> 审视范围：`architectures/consroute/plan.md` + `views.md`（据论文）、`code-4plus1.md`（据代码 `implementations/consroute/`）。
> 结论汇总：**论文侧文档基本忠于论文（1 处过度具体化存疑）· 代码侧 4+1 视图与代码一致（file:line 复核通过，但发现 1 处训练损失与论文不符）· 实现「部分符合」**（其中两处结论已由 §0 修复记录勘误）。
> 数据来源：`notes/2603.21237-ConsRoute.md`（论文精读）、`implementations/consroute/`（代码，逐文件核实）。

## 0. 修复记录（终核 `VERIFY.md` 后勘误）

上一轮本 REVIEW 的两处结论，经 `VERIFY.md` 回 arXiv 2603.21237 原文逐字复核后**判定错误**，本轮勘误如下（见 `VERIFY.md` 汇总表 C1/C4/C5/C6）：

1. **「MSE 无法佐证 / 应更正为 BCE」方向错误**（原 §1 存疑、§3 第 1 条、§3 建议①）：论文 Eq.8 **确为 MSE**（§IV-C4 "Predictor Training" 逐字 "mean squared error (MSE)"），`plan.md` §1.3「用 MSE 回归」**正确**；是**代码** `predictor.py:115` 实现为 **BCE**（sigmoid+BCE 梯度），偏离论文 Eq.8。正确结论：审计「MSE」标注**保留**（忠于论文），判定改为「代码实现 BCE，偏离论文 Eq.8」——**不是**把「MSE」改成「BCE」。
2. **「τ1/τ2 论文只给语义方向」错误**（原 §1 表、§3 第 4 条）：论文 Algorithm 1 Lines 6–11 **给了逐字三分支**（τ1>τ2）——`if Ŝ(x)>τ1 → DLM；else if Ŝ(x)>τ2 → ELM；else → CLM`；代码 `objective.py:89-108` 把 device 门限命名为 `tau2`、cloud 门限命名为 `tau1`（要求 `tau1 ≤ tau2`），为**代码偏离论文**（符号约定对调），非「论文只给语义方向」。

其余结论经 `VERIFY.md` 逐项复核均成立（C2/C3/C8/C10/C11/C12）；「5M 参数」「§V-C1」亦已由原文证实（C2）。

## 1. 论文侧审视：plan.md / views.md 是否忠于论文

**结论：基本忠于论文，分层正确；发现 1 处无法从 notes 佐证的具体化。**

| 核对项 | plan.md/views.md 表述 | 与 notes 对照 | 判定 |
|---|---|---|---|
| 决策单元 | per-query，端/边/云选一 tier | notes「每个查询选一个 tier」 | ✅ |
| 输入信号 | query+指令+`[EOS]` 的 DLM prefill 末 token `h_T`（Eq.2） | notes 一致 | ✅ |
| 打分 | 轻量 MLP `f_θ` 预测 `Ŝ(x)`（Eq.7） | notes 一致 | ✅ |
| 训练信号 | reranker 相似度 + 增强信号（Eq.3–5）→ 融合（Eq.6） | notes 一致 | ✅ |
| 阈值 | K-means + elbow 定 K，每簇 BO 学 (τ1,τ2)，`U=λ1Acc−λ2Lat−λ3Cost`（Eq.9），在线增量 BO（Eq.10） | notes 一致 | ✅ |
| 质量/成本/延迟口径 | Acc 正确率 / 激活参数×token（无 $）/ 端到端 ms | notes 一致（三维齐全） | ✅ |
| τ1/τ2 分支 | plan.md 注明「论文 Algorithm 1 给了逐字三分支（τ1>τ2）」（已勘误） | notes 已更正 | ✅（勘误后，见 §0） |

分层核查：`plan.md`/`views.md` 分层符合定稿模板，`views.md` 明确「不是据实现代码」。

**发现（存疑）**：`plan.md` §1.3 称「用 **MSE** 对融合软标签回归（Eq.8）」与「MLP 仅 **5M 参数**（§V-C1）」、`views.md` 引用「§V-C1」「§V-C2」。**notes 均未记录「MSE」「5M 参数」及这两个小节号**，本次审视无法从现有笔记佐证。→ 建议回原始论文 §V / Eq.8 复核；若属实则回填 notes，否则删除「MSE」「5M」等过度具体化表述以免编造风险。**（已勘误：经 `VERIFY.md` 回原文证实——Eq.8 确为 MSE、§V-C1 确有「only 5M parameters」，见 §0 修复记录①）**

## 2. 代码侧审视：code-4plus1.md 是否与代码一致

**结论：file:line 全部核实通过；但代码侧发现 1 处与论文方案的实质偏差（见 §3 第一条）。**

| code-4plus1.md 引用 | 实际代码 | 判定 |
|---|---|---|
| `types.py` Endpoint(14)/Observation(49)/TierOutcome(67)/TrainingSample(83)/RouteDecision(103) | 匹配 | ✅ |
| `encoder.py` QueryRepresenter(26)/HiddenStateRepresenter(35)/HashFeatureRepresenter(83) | 匹配 | ✅ |
| `predictor.py` MLPConsistencyPredictor(38)/fit(75)/predict(135) | 匹配 | ✅ |
| `cluster.py` kmeans(19)/elbow_k(82)/assign_cluster(111) | 匹配 | ✅ |
| `objective.py` UtilityScorer(32)/cost_of(84)/route_tier(89)/cluster_objective(114) | 匹配 | ✅ |
| `thresholds.py` GridSearchOptimizer(31)/BayesianOptimizer(121) | 匹配 | ✅ |
| `router.py` ConsRouteRouter(38)/fit(68)/route(117) | 匹配 | ✅ |

Mermaid 依赖方向与代码 import 一致；开发视图「纯 Python 标准库」「8 模块」「4 测试文件」与 `README.md` §2/§6 一致。

## 3. 实现是否符合架构方案（复核 + 补充 IMPLEMENTATION_AUDIT.md §4）

**结论：部分符合。**

### 符合项（已复核，与 IMPLEMENTATION_AUDIT.md §4 基本一致）

| 论文成分 | 证据 | 判定 |
|---|---|---|
| 轻量 MLP 单隐层 sigmoid 预测 `Ŝ(x)`（Eq.7） | `predictor.py:38-66`（`_forward` 单隐层）、`predictor.py:135 predict` | ✅（结构符合） |
| K-means + elbow 定 K | `cluster.py:19 kmeans`、`cluster.py:82 elbow_k` | ✅ |
| `U=λ1·Acc−λ2·Latency−λ3·Cost`（Eq.9） | `objective.py:76 utility`（延迟/成本 device=0、cloud=1 归一化） | ✅ |
| cost = 激活参数 × 生成 token | `objective.py:84 cost_of` | ✅ |
| 三层路由语义（最便宜且预期一致） | `objective.py:89 route_tier`（`Ŝ≥τ2→device` 等） | ✅ |
| 贝叶斯优化阈值 | `thresholds.py:121 BayesianOptimizer`（RBF GP + EI） | ✅ |

### 降级项（README 第四节已标注，已复核）

| 论文 | 实现替代 | 证据 |
|---|---|---|
| DLM prefill `[EOS]` 隐状态 `h_T` | `HiddenStateRepresenter`（注入）/ `HashFeatureRepresenter`（回退） | `encoder.py:35` / `encoder.py:83` |
| Qwen3-Reranker-4B / DeepSeek-V3 一致性标签 | `TrainingSample.consistency` 注入（合成） | `types.py:83`、`simulator.py` |
| 在线增量 BO 更新 | 无（仅离线 fit 每簇一次 BO） | `router.py:107`、README 第四节 |

### gap / 偏差 / 风险（**含本次新发现 2 条**，其余复核确认）

1. **⚠️ 新发现：训练损失与论文侧文档不符（代码 BCE vs plan.md 称 MSE）**。论文侧 `plan.md` §1.3 记 Eq.8 为 **MSE** 回归融合软标签；代码 `predictor.py:115`（`d_z2 = out - y  # dL/dz2 for sigmoid output + BCE`）为 **binary cross-entropy**（sigmoid 输出的 BCE 梯度，非 MSE 的 `(out−y)·out·(1−out)`），docstring（`predictor.py:6-7`）亦明言 "binary cross-entropy"。**现有 IMPLEMENTATION_AUDIT.md §4 的「（MSE fit:75）」标注与代码不符**——此「应更正为 BCE」**方向错误**（已勘误，见 §0 修复记录①：论文 Eq.8 确为 MSE，审计「MSE」忠于论文应保留，判定应改为「代码 BCE 偏离」）。
2. **⚠️ 新发现：MLP 规模未在 README 降级表显式标注**。论文侧称「5M 参数」，代码 `MLPConsistencyPredictor(input_dim=dim, hidden_dim=16)`（`router.py:81`，≈144 参数）为结构复现的小规模替身；README 第四节 fidelity 表未单列「MLP 规模」（只列了 `h_T`/标签/在线 BO/成本轴四项）。→ 建议：README §4 增补一行「5M MLP → hidden_dim=16 小规模结构复现」，与 hera 的「500M→小规模」标注对齐。**（已修复：README §4 已补「MLP 规模」行）**
3. **在线增量 BO 未实现**（论文 Eq.10）：只在离线 `fit` 每簇跑一次 BO（`router.py:107`），README 已明言不做在线增量。→ 相对论文最实质的缺失（分布漂移在线适应能力缺失）。
4. **τ1/τ2 符号约定与论文对调**（`objective.py:89-108`）：论文 Algorithm 1 给确切约束 τ1>τ2 与逐字分支 `Ŝ>τ1→DLM / Ŝ>τ2→ELM / else→CLM`（非「只给语义方向」）；代码把 device 门限命名为 `tau2`、cloud 门限命名为 `tau1`（要求 `tau1 ≤ tau2`），为代码偏离论文（已勘误，见 §0 修复记录②；README 第五节第 1 条已声明）。
5. **λ1/λ2/λ3 论文未给数值**，默认 `(1.0, 0.2, 0.2)`（`objective.py:28`，README 已声明）。
6. **elbow 用 Kneedle 风格**（`cluster.py:82`）：论文只说「elbow 定 K」（README 已声明）。

> **修复记录**：C10 前文第 3 条「在线增量 BO 未实现」gap 已关闭——在线增量 BO 已实现（见 PR #114：`router.refresh_thresholds`），fidelity 边界（需窗口各 tier outcomes 注入）保留。

**建议**（本轮部分落实）：① ~~更正审计/README「MSE」为「BCE」~~ **方向错误**（应保留「MSE」忠于论文、判定改为代码 BCE 偏离，见 §0 修复记录①）；② README 降级表补「MLP 规模」一行——**已修复**；③ 为还原在线能力加「新批量到达 → 相关簇增量 BO」入口——**已实现**（PR #114 `router.refresh_thresholds`）；④ 复核 §V-C1「5M 参数」出处——**已证实**（§V-C1 确有「only 5M parameters」）。
