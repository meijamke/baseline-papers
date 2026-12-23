# Feasibility-Condition 终核 VERIFY.md（以论文原文为唯一事实）

> 终核工单 #96 组④。本文件**以论文原文为唯一事实**，逐项复核上一轮 `REVIEW.md` 的审视结论。
> 论文事实来源 = `raw/2611.05394-Feasibility-Condition.txt`（在库全文 dump）＋ `raw/2611.05394-Feasibility-Condition.html`（对 txt 因 MathJax 抽取丢行内数学/部分散文处，回 HTML 取 `<p>` 原文与 `<math alttext>`）。逐字引文给 §/式号 + dump 行号。
> 只写本 `VERIFY.md`；不改 `REVIEW.md`/`plan.md`/`views.md`/`code-4plus1.md`/实现代码/共享汇总（文件隔离）。

## 一、汇总表

| # | 争议点（REVIEW 原结论） | REVIEW 原判定 | 终核归类 | 结论 |
|---|---|---|---|---|
| F1 | 式(1) 升级率 e = s(1-q) + f·q | ✅ 一致 | 都不偏离 | 符合（txt:347） |
| F2 | 式(2) 成本比 κ = c_L/c_D | ✅ 一致 | 都不偏离 | 符合（txt:362） |
| F3 | 式(3) 成本约束 e < 1-κ | ✅ 一致 | 都不偏离 | 符合（txt:755） |
| F4 | 式(4) 级联误差 E_cascade = (1-q)(1-s) + u·e | ✅ 一致 | 都不偏离 | 符合（txt:769） |
| F5 | 式(5) 质量约束 ≤ u+δ | ✅ 一致 | 都不偏离 | 符合（txt:774） |
| F6 | 式(6) 命题 1 κ < 1-e_q | ✅ 一致 | 都不偏离 | 符合（txt:801） |
| F7 | 式(7) 下界 κ*_floor = δ/[(1-q)-u] | ✅ 一致 | 都不偏离 | 符合（txt:829） |
| F8 | 式(8) 上界 κ*_ceil = 1-[(1-q)-u-δ]/(1-u) | ✅ 一致 | 都不偏离 | 符合（txt:843） |
| F9 | 式(9) 样本预算 N* = δ/(κ[(1-q)-u]) | ✅ 一致 | 都不偏离 | 符合（txt:897） |
| F10 | §6.5 worked point 0.057/0.65 | ✅ 逐字可复现 | 都不偏离 | 符合（txt:931/934，test 校验） |
| F11 | §6.3 三段划分 unconditional/conditional/impossible | ✅ 一致 | 都不偏离 | 符合（txt:821/865） |
| F12 | 延迟 (B) 并入成本、无独立轴 | ✅ 一致（如实反映） | 都不偏离 | 符合（txt:1379 / html:1561） |
| F13 | 一般 ROC 中间曲线 → binormal 参数化 | 文档化选择 | 论文未规定=实现选择 | 属实（§10.1 明言） |
| F14 | 三层链 → 每 seam 一个两层级实例的组合论证 | 文档化选择 | 都不偏离（正确反映 §10.1） | 属实 |
| F15 | 逐层 q/c_L 数值论文未给 → 文档化示例 | 文档化选择 | 论文未规定=实现选择 | 属实 |
| F16 | 置信信号数据论文无 → 合成双正态 | 文档化选择 | 论文未规定=实现选择 | 属实 |
| F17 | 无实验/无数据集（position paper） | 如实 | 都不偏离 | 符合（txt:147） |
| F18 | cost 单位抽象（binding currency money/energy/throughput） | gap | 都不偏离 | 符合（html:558） |

## 二、逐项展开

### F1–F9 闭式量（式(1)–(9)）

**论文原文**（`raw/2611.05394-Feasibility-Condition.txt`，式号在行末）：
- 式(1)（txt:347）*"e = s(1-q) + f·q"*；
- 式(2)（txt:362）*"κ = c_L/c_D"*；
- 式(3)（txt:755）*"c_L + e·c_D < c_D ⟺ e < 1-κ"*；
- 式(4)（txt:769）*"E_cascade = (1-q)(1-s) + u·e"*（展开 `=(1-q)(1-s) + u[qf+(1-q)s]`）；
- 式(5)（txt:774）*"(1-q)(1-s) + u·e ≤ u + δ"*；
- 命题 1 式(6)（txt:791/801）*"κ < 1 - e_q"*；
- 推论 1 式(7)（txt:820/829）*"κ*_floor = δ/[(1-q)-u]"*；
- 推论 2 式(8)（txt:835/843）*"κ*_ceil = 1 - [(1-q)-u-δ]/(1-u)"*；
- 式(9)（txt:897）*"N* = δ/(κ[(1-q)-u])"*。

**代码**：`condition.py:29` `escalation_rate`、`condition.py:99` `feasible`、`condition.py:78` `kappa_floor`、`condition.py:86` `kappa_ceil`、`condition.py:53` `cost_feasible`、`condition.py:39` `cascade_error`、`condition.py:58` `quality_feasible`、`condition.py:104` `sample_budget_floor`；`models.py:86-89` `CostModel.kappa`。
**结论**：**都不偏离**（九个闭式量逐式逐字对应，符号与论文 Table 1 一致）。

### F10 §6.5 worked point 0.057/0.65

**论文原文**（§6.5，txt:926-934）：*"A worked point … (1-q)-u=0.35 … κ*_floor = 0.02/0.35 ≈ 0.057 … κ*_ceil = 1 - 0.33/0.95 ≈ 0.65"*（q=0.6, u=0.05, δ=0.02，txt:949-951）。
**代码**：`offline.py:44` `Workload(q=0.6, u=0.05, delta=0.02)`；`offline.py:46-47` `kappa_floor`/`kappa_ceil` → 0.0571/0.6526；`tests/test_condition.py:104-107` `test_worked_point_matches_paper` 断言 `≈0.057`/`≈0.65`。
**结论**：**都不偏离**（0.057/0.65 逐字可复现，单测背对背校验）。

### F11 §6.3 三段划分

**论文原文**：§6.3（txt:850）+ 推论 1 标题（txt:821）*"(Signal-free floor; conditional impossibility)"*、§6.3（txt:865）*"feasibility becomes unconditional"*；三段 = κ<floor 无条件 / floor≤κ<ceil 条件 / κ≥ceil 绝对不可能（推论 2）。
**代码**：`condition.py:117-146` `Regime`（`unconditional`/`conditional`/`impossible`）、`condition.py:149-151` `classify`。
**结论**：**都不偏离**（三段语义与推论 1/2 + §6.3 一致）。

### F12 延迟 (B) 并入成本

**论文原文**：§10.1（txt:1379）*"Cost is a single scalar, and latency is folded into it."*；HTML:1561 完整句 *"The ratio κ collapses money, energy, throughput, and latency into one number."*。
**代码**：全包无 latency 字段/轴（README §三如实记录）。
**结论**：**都不偏离**（「延迟折叠进 κ、无独立轴」逐字有据）。

### F13 一般 ROC 中间曲线 → binormal（唯一文档化选择点）

**论文原文**：§10.1（txt:1375/1378）*"e_q … is defined operationally; its exact shape depends on the router's ROC parameterization … a reader … would supply an ROC model (for example binormal) that we leave open"*。
**代码**：`roc.py:84` `BinormalROC`：`s = Φ(a + b·Φ⁻¹(f))`；`roc.py:114` `min_escalation_for_quality` 2000 点扫描取最小 e。
**结论**：**论文未规定=实现选择**（§10.1 明言一般 ROC 不 commit、未封闭求解，binormal 是论文点名的候选参数化；`test_roc.py` 用对角/完美两端复现闭式值校验中间曲线不越界）。

### F14 三层链 → 组合论证

**论文原文**：§10.1（txt:1351-1362）*"The analysis is two-tier. … each seam in a chain is a two-tier decision subject to its own instance of Proposition 1 … Confidence: moderate; this is a composition argument, not a derivation"*（另 txt:1501 *"generalizing it to a chain of tiers requires either proving the composition argument … or finding the cross-tier interaction"*）。
**代码**：`topology.py:101-117` `chain_feasibility`（每 seam 一个两层级命题 1 实例）、`topology.py:119-120` `chain_feasible ⟺ all`。
**结论**：**都不偏离**（正确反映「未证明多层级 + 组合论证」这一论文本义，非伪称证明）。

### F15 逐层 q/c_L 数值论文未给

**论文事实**：论文只给 worked point 的 q=0.6/u=0.05/δ=0.02（§6.5），**未给 local/edge/regional 逐层 q 与 c_L**。
**代码**：`topology.py:152-169` `make_default_topology` 文档化示例（q 0.60/0.70/0.80、c_L 0.05/0.20/0.55、c_D=1.0），docstring 明言「数值为示例，非论文实测」。
**结论**：**论文未规定=实现选择**（README §六声明）。

### F16 置信信号数据论文无

**论文事实**：position paper，无数据集无数值实验。
**代码**：`synthetic.py:49` `make_synthetic_queries` 双正态信号（a 控判别强度），与 `roc.py` binormal 互相对拍（`test_synthetic.py`）。
**结论**：**论文未规定=实现选择**（合成验证覆盖理论模型，README §六声明）。

### F17 无实验/无数据集（position paper）

**论文原文**（§1，txt:146-147）*"We do not implement or evaluate that architecture here. This is a position …"*。
**代码/文档**：`README.md:10-13` 如实记录「position paper、无代码无数据集、本目录是 §6 闭式条件计算器复现」。
**结论**：**都不偏离**（逐字有据）。

### F18 cost 单位抽象

**论文原文**（§2.4，html:558）*"… both in the operator's binding currency (money, energy, or throughput). We define the architecture cost ratio κ = c_L/c_D"*（txt 因数学抽取丢该行，回 HTML 取）。
**代码**：`models.py:66-89` `CostModel` 只存标量 c_L/c_D，docstring（`models.py:75`）明言「binding currency: money/energy/throughput，§2.4」。
**结论**：**都不偏离**（复合/抽象边际成本口径逐字对应，未具体化为 $/token、FLOPs、J 或内存，README §三/§六声明）。

## 三、终核总评

Feasibility-Condition 的 REVIEW 结论**整体忠实、无编造**：式(1)–(9)、命题 1、推论 1/2、§6.5 worked point 0.057/0.65、§6.3 三段划分、§2.4 成本口径（binding currency money/energy/throughput）、§10.1 延迟折叠进 κ、position paper「不实现不评估」——全部能在 raw dump 逐字溯源（式号 + 行号齐备），worked point 0.057/0.65 由 `test_condition.py:104` 背对背校验。

**一处如实补充**：F13 binormal 是唯一「论文未规定=实现选择」的理论缺口——§10.1 明言一般 ROC 的 `e_q`「defined operationally」且「不 commit 参数化」，实现用 §10.1 点名的 binormal 内插中间曲线（`roc.py:84`），对角/完美两端由推论 1/2 的闭式值校验（`test_roc.py`），不越界、非伪造；REVIEW 已正确将其标为「文档化选择」而非论文结论。

三层链（F14）严格按 §10.1「composition argument, not a derivation」实现，不引入跨层交互、不伪称证明；逐层数值（F15）与置信信号数据（F16）均为文档化示例/合成，README §六 已声明。**本组无「文档偏离论文」、无「代码偏离论文」，全部为「都不偏离」或「论文未规定=实现选择」，REVIEW 与 README §六 已逐项声明，结论成立。**