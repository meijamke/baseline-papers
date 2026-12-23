# ConsRoute VERIFY.md — 终核（以论文原文 arXiv 2603.21237 为唯一事实）

> 终核对象：`architectures/consroute/` 的 `plan.md` / `views.md`（据论文）、`code-4plus1.md`（据代码），及上一轮 `REVIEW.md` 的结论。
> 事实基准：arXiv 2603.21237 全文（HTML 转文本，公式 alttext 为 LaTeX）。本组 raw/ 无独立 dump，故回 arXiv 原文逐字核对。
> 结论汇总：**REVIEW 的两处「无法佐证」现均已回原文证实；但 REVIEW 的 3 处结论需纠正——① Eq.8 确为 MSE（plan.md 正确、代码 BCE 偏离论文）；② 论文 Algorithm 1 给了逐字 τ1/τ2 分支（plan.md「未给逐字 if」为文档偏离论文）；③ 代码 τ1/τ2 符号约定与论文相反（代码偏离论文）。**

## 汇总表

| # | 争议点 | 偏离类型 | 结论 |
|---|---|---|---|
| C1 | 训练损失 Eq.8 是 MSE 还是 BCE | 代码偏离论文 | 论文 Eq.8 = **MSE**；plan.md「MSE」正确；代码 `predictor.py:115` 用 **BCE**，偏离论文 |
| C2 | 「MLP 仅 5M 参数（§V-C1）」原文是否有 | 都不偏离 | 论文 §V-C1 原文「only 5M parameters」确有，plan.md 正确 |
| C3 | §V-C1 / §V-C2 小节号是否存在 | 都不偏离 | 两节均在论文中存在（§V-C1/§V-C2） |
| C4 | τ1/τ2 分支论文是否给「逐字 if」 | 文档偏离论文 | 论文 Algorithm 1 Lines 6–11 给了逐字分支；plan.md/notes「未给逐字 if」错误 |
| C5 | 代码 τ1/τ2 符号约定 vs 论文 | 代码偏离论文 | 论文 τ1>τ2 且 Ŝ>τ1→DLM；代码 τ1≤τ2 且 score≥tau2→device（符号对调） |
| C6 | IMPLEMENTATION_AUDIT「MSE fit:75」标注 | 都偏离（纠正 REVIEW 结论） | 审计「MSE」与论文一致但与代码不符；REVIEW「应更正为 BCE」方向错误 |
| C7 | views.md「Mapping rich…single scalar」引用出处 | 文档偏离论文（轻微） | 该逐字句在论文 §I（Intro），非 views.md 标的 §IV-C1（§IV-C1 为改写版） |
| C8 | 「40% 削减」口径（相对 cloud-only） | 都不偏离 | 论文 §V-B1 确认「relative to a cloud-only strategy」 |
| C9 | MLP 5M → hidden_dim=16 小规模替身 | 论文未规定 = 实现选择 | 论文只给「lightweight MLP」，未规定具体隐层宽度；降级属实现选择 |
| C10 | 在线增量 BO（Eq.10 / Algorithm 2 Lines 12–26）未实现 | 代码偏离论文 | 论文有在线增量 BO；代码 `router.py:107` 仅离线 fit 每簇跑一次 BO（README 已声明降级） |
| C11 | λ1/λ2/λ3 数值 | 论文未规定 = 实现选择 | 论文只给 λ1,λ2,λ3>0；代码默认 (1.0,0.2,0.2)（`objective.py:28`） |
| C12 | elbow 定 K 的具体算法 | 论文未规定 = 实现选择 | 论文只说 "elbow method"；代码用 Kneedle 风格（`cluster.py:82`） |

## 逐项展开

### C1 — Eq.8 训练损失：MSE 还是 BCE

- **论文原文**（§IV-C4 "Predictor Training"，式(8)）："The model is trained to minimize the **mean squared error (MSE)** loss against the fused soft label: $\mathcal{L}_{\mathrm{mse}}=\|\hat{S}(x_{i})-S_{\mathrm{fused}}(x_{i})\|^{2}$"。
- **文档**：`plan.md:18`「用 MSE 对融合软标签回归（Eq.8）」、`plan.md:31`「预测器损失 = MSE（Eq.8）」、`views.md:45`「MLP MSE 训练」。→ 与论文一致。
- **代码**：`predictor.py:6` docstring 明言 "trained with **binary cross-entropy**"；`predictor.py:115` `d_z2 = out - float(y)  # dL/dz2 for sigmoid output + BCE`（sigmoid+BCE 梯度，非 MSE 的 `(out−y)·out·(1−out)`）。
- **结论**：**代码偏离论文**。论文 Eq.8 为 MSE，代码为 BCE。plan.md 的「MSE」表述正确；上一轮 REVIEW.md:23 的「MSE 无法佐证」已由原文证伪——原文确为 MSE。

### C2 — 「MLP 仅 5M 参数（§V-C1）」是否存在

- **论文原文**（§V-C1 "Routing Latency and Device-Side Extra Resource Overhead"）："The MLP itself has only **5M parameters**, adding negligible computation and memory overhead."。§V-C1 节标题在正文可见。
- **文档**：`plan.md:18`「MLP 仅 5M 参数（§V-C1）」。
- **结论**：**都不偏离**。REVIEW.md:23 的「5M 参数无法佐证」已由原文证实——§V-C1 确有「only 5M parameters」。

### C3 — §V-C1 / §V-C2 小节号

- **论文原文**：§V-C1 "Routing Latency and Device-Side Extra Resource Overhead"；§V-C2 "Effect of Prompting Strategies on Routing"（正文目录/节标题）。
- **文档**：`views.md:53` 引 §V-C2（提示引导表示）、`views.md:55` 引 §III-C（成本口径）。
- **结论**：**都不偏离**。两节均在论文中，引用正确。

### C4 — τ1/τ2 分支：论文是否给「逐字 if」

- **论文原文**（Algorithm 1 "Consistency-Guided Hierarchical Routing with Adaptive Thresholds"，Lines 6–11）：
  `if Ŝ(x) > τ1 then return DLM；else if Ŝ(x) > τ2 then return ELM；else return CLM`。
- **文档**：`plan.md:22`「论文只给语义方向……未给逐字 if 分支（notes 存疑①）」；`notes/2603.21237-ConsRoute.md:10` 存疑①「τ1/τ2 分支映射只给语义方向，未给逐字 if 分支」。
- **结论**：**文档偏离论文**。论文 Algorithm 1 明确给了逐字三分支（Ŝ>τ1→DLM、Ŝ>τ2→ELM、else→CLM）。plan.md/notes 的「未给逐字 if」与论文不符，需纠正（见 C5 一并处理符号约定）。

### C5 — 代码 τ1/τ2 符号约定 vs 论文

- **论文原文**：§IV-D "Cluster-Based Bayesian Optimization" 与 Algorithm 2 Line 7 均写 **τ1(k) > τ2(k)**；Algorithm 1 用 τ1 作 DLM（最高 tier）门限。
- **代码**：`objective.py:102` `if tau1 > tau2: raise ValueError("tau1 must be <= tau2")`；`objective.py:104-108` `score >= tau2 → "device"`、`tau1 <= score < tau2 → "edge"`、`score < tau1 → "cloud"`。即代码把「device 门限」命名为 `tau2`、「cloud 门限」命名为 `tau1`，且要求 tau1 ≤ tau2。
- **结论**：**代码偏离论文**（符号/不等式方向对调）。路由语义方向（高一致性→device、低→cloud）与论文一致，但 τ1/τ2 两个符号的语义与大小关系被对调，且边界从论文的严格 `>` 改为 `>=`。REVIEW.md:69 把此点归为「论文只给语义方向」是错误的——论文给了确切约束 τ1>τ2 与确切分支。

### C6 — IMPLEMENTATION_AUDIT.md「MSE fit:75」标注

- **论文原文**：Eq.8 = MSE（见 C1）。
- **审计现状**：`IMPLEMENTATION_AUDIT.md:133`「MLP f_θ 预测一致性 Ŝ(x)（式(7)/(8)）｜ predictor.py:38 MLPConsistencyPredictor（**MSE fit:75**）｜ ✅ 一致」。
- **代码**：`predictor.py:115` 为 BCE（见 C1）。
- **结论**：**都偏离（并纠正 REVIEW 结论）**。审计「MSE」一词与**论文**一致、与**代码**（BCE）不符，「✅ 一致」不成立。上一轮 REVIEW.md:66 建议「更正审计 MSE→BCE」**方向错误**——正确做法是：审计的「MSE」标注保留（忠于论文 Eq.8），但「✅ 一致」应改为「代码实现 BCE，偏离论文 Eq.8 MSE」。

### C7 — views.md「Mapping rich…single scalar」引用出处

- **论文原文**（§I Introduction，逐字）："Mapping rich, structured text outputs to a single scalar inevitably discards fine-grained semantic information and fails to capture nuanced inconsistencies between model responses."。§IV-C1 "Motivation" 是改写版："This two-step compression discards much of the fine-grained relational information…"。
- **文档**：`views.md:51` 将该逐字句标为「（§IV-C1）」。
- **结论**：**文档偏离论文（轻微）**。逐字引文出自 §I（Introduction），非 §IV-C1；§IV-C1 只有同义改写。内容忠实，仅章节号标注有误。

### C8 — 「40% 削减」口径

- **论文原文**：Abstract「reducing end-to-end latency and inference cost by **nearly 40%**」；§V-B1「ConsRoute achieves near-cloud performance (≥95%) using only 60%–65% of the latency required by a **cloud-only strategy**……only about 70% of the cloud-only cost」。
- **文档**：`notes/2603.21237-ConsRoute.md:10` 存疑②「40% 削减是相对 cloud-only」。
- **结论**：**都不偏离**。notes 存疑②证实：40% 削减是相对 cloud-only 基线，非绝对量。

### C9 — MLP 5M → hidden_dim=16 小规模替身

- **论文原文**：§IV-C 只写 "a lightweight MLP head f_θ"（式(7)），§V-C1 写 "only 5M parameters"，未规定隐层宽度。
- **代码**：`router.py:81` `MLPConsistencyPredictor(input_dim=dim, hidden_dim=16)`；`predictor.py:41` 默认 `hidden_dim=16`（≈百级参数，非 5M）。
- **结论**：**论文未规定 = 实现选择**。论文未规定具体隐层结构/宽度，代码用 `hidden_dim=16` 的离线结构替身属合理降级；REVIEW.md:67 建议在 README 降级表单列「MLP 规模」仍成立（作为实现降级声明，非论文偏离）。

### C10 — 在线增量 BO 未实现

- **论文原文**：§IV-D "Online Adaptation of Cluster Thresholds" + 式(10)（per-query utility）+ Algorithm 2 Lines 12–26（streaming 阶段每 M 个请求对相关簇做增量 BO 刷新阈值）。
- **代码**：`router.py:102-108` 仅在离线 `fit` 中每簇跑一次 `optimizer.optimize(objective)`，无在线增量更新入口（README 第四节已明言不做在线增量）。
- **结论**：**代码偏离论文（缺失，已声明）**。论文明确包含在线增量 BO（式(10)、Algorithm 2 在线阶段），代码未实现；这是一处已如实声明的降级，非隐藏偏离。REVIEW.md:68 的判定成立。

### C11 — λ1/λ2/λ3 数值

- **论文原文**：§IV-D 只写 "λ1,λ2,λ3>0" 与比率 κ1=λ1/λ2、κ2=λ1/λ3（§V-D3 做敏感性分析），未给固定数值。
- **代码**：`objective.py:28` 默认 `DEFAULT_LAMBDAS=(1.0, 0.2, 0.2)`（README 已声明可调）。
- **结论**：**论文未规定 = 实现选择**。

### C12 — elbow 定 K

- **论文原文**：§IV-D "The number of clusters K is automatically determined using the elbow method [32]"，未指定具体 knee 检测算法。
- **代码**：`cluster.py:82` `elbow_k` 用 Kneedle 风格（README 已声明）。
- **结论**：**论文未规定 = 实现选择**。
