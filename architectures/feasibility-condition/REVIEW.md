# Feasibility-Condition 架构审视 REVIEW.md（据论文 · 据代码）

> 本文件为 issue #87 组④「structure-aware-uncertainty / hybridinfer / feasibility-condition」的第 3 步产出：逐项对照 `plan.md`/`views.md`（据论文）与 `implementations/feasibility-condition/`（据代码）。
> **本轮只列 gap、不改代码。** 结论 = 符合 / 部分符合 / 不符合；每条给证据（`文件:行号/函数`）+ 建议。
> 论文是 **position paper**（§1 明言 *"We do not implement or evaluate that architecture here."*），无代码无数据集，本目录是「§6 闭式条件计算器 + 参数扫描 + 三层拓扑判定」的本地参考实现（`README.md:10-13`）。

## 总评

**结论：部分符合（闭式条件/阈值逐字一致；一般 ROC 与三层链为文档化选择）。** 论文的**理论成分**（升级率式(1)、成本比式(2)、成本/质量约束式(3)(4)(5)、命题 1 式(6)、上下界式(7)(8)、样本预算式(9)、§6.5 worked point）**全部逐式实现，且 worked point 数值 0.057/0.65 逐字可复现**（`test_condition.py` 校验）；但一般 ROC 的 e_q 中间曲线（§10.1 明言未封闭求解）用 binormal 参数化、三层链用「每 seam 一个两层级实例」的组合论证（§10.1 明言未证明多层级），这两处是显式选择，非论文实验结论（README §六已诚实标注）。

## 符合项（算法/公式一致）

| 论文成分 | 证据 | 判定 |
|---|---|---|
| 式(1) 升级率 `e = s(1-q) + f·q` | `escalation_rate`(`condition.py:29`) | ✅ 一致 |
| 式(2) 成本比 `κ = c_L/c_D` | `CostModel.kappa`(`models.py:86-89`) | ✅ 一致 |
| 式(3) 成本约束 `e < 1-κ` | `cost_feasible`(`condition.py:53`) | ✅ 一致 |
| 式(4) 级联误差 `E_cascade = (1-q)(1-s) + u·e` | `cascade_error`(`condition.py:39`) | ✅ 一致 |
| 式(5) 质量约束 `≤ u + δ` | `quality_feasible`(`condition.py:58`) / `quality_feasible_by_error`(63) | ✅ 一致 |
| 式(6) 命题 1 `κ < 1 - e_q` | `feasible`(`condition.py:99`) | ✅ 一致 |
| 式(7) 下界 `κ*_floor = δ/[(1-q)-u]` | `kappa_floor`(`condition.py:78`) | ✅ 一致 |
| 式(8) 上界 `κ*_ceil = 1 - [(1-q)-u-δ]/(1-u)` | `kappa_ceil`(`condition.py:86`) | ✅ 一致 |
| 式(9) 样本预算 `N* = δ/(κ[(1-q)-u])` | `sample_budget_floor`(`condition.py:104`) | ✅ 一致 |
| §6.5 worked point 0.057/0.65 | `offline.py:44-47` 复现 0.0571/0.6526（`test_worked_point_matches_paper` 校验） | ✅ 一致 |
| §6.3 三段划分 | `Regime`/`classify`(`condition.py:117/149`)：unconditional/conditional/impossible | ✅ 一致 |
| 延迟 (B) 并入成本、无独立轴 | 全包无 latency 字段/轴（README §三） | ✅ 一致（如实反映） |

## 降级项 / 文档化选择（fidelity 边界，README §六 已标注）

| 论文 | 实现替代 / 状态 | 证据 |
|---|---|---|
| 一般 ROC 的 e_q 中间曲线（§10.1 未封闭求解） | `BinormalROC` 参数化 + 数值扫描取最小 e | `roc.py:84`、`min_escalation_for_quality`(`roc.py:114`) |
| 三层链（§10.1 仅组合论证，未证明多层级） | `TierTopology`：每 seam 一个两层级实例，链可行 ⟺ 所有 seam 可行 | `topology.py:101-120` |
| 逐层 q/c_L 数值（论文未给） | `make_default_topology` 文档化示例（q 0.60/0.70/0.80） | `topology.py:152-169` |
| 置信信号数据（论文无） | `make_synthetic_queries` 双正态信号（a 控判别强度） | `synthetic.py:49` |
| 无实验/无数据集（position paper） | 参数扫描 + 合成验证覆盖理论模型 | `README.md:10-13` |

## gap / 偏差 / 风险

1. **一般 ROC 中间曲线是 binormal 选择**（`roc.py:84`）：论文 §10.1 明言一般 ROC 的 e_q「defined operationally」、需自备参数化；实现用 `Φ(a+b·Φ⁻¹(f))`（§10.1 点名的例子）+ 2000 点扫描，对角/完美两端由 `test_roc.py` 校验复现闭式值。→ 风险：中间曲线形状依赖参数化，非论文唯一结论。
2. **三层链是组合论证而非证明**（`topology.py:101`）：论文 §10.1 明言 *"We do not prove the multi-tier case"*，实现按「链可行 ⟺ 所有 seam 可行」合成，不引入跨层交互。→ 风险：真实三层链若有跨层耦合，此合成判定可能过松。
3. **逐层数值是文档化示例**（`topology.py:152-169`）：local/edge/regional 的 q（0.60/0.70/0.80）与 c_L 论文未给，实现取 worked point 的 u=0.05/δ=0.02 + 自设逐层值。→ 风险：三层拓扑 demo 的「local 是绑定 seam」结论只在示例数值下成立。
4. **cost 单位抽象**（`models.py:66-84`）：`CostModel` 只存标量 c_L/c_D，绑定货币（money/energy/throughput）由调用方解释，未具体化为 $/token、FLOPs、J 或内存（README §三/§六）。
5. **延迟无独立轴**（README §三）：κ 已折叠延迟（§10.1），故本实现不提供独立延迟维度，如实反映「质量-成本」二维、成本内含延迟。

## 建议（本轮不改）

- 接真实信号只需实现 `ROC` 接口（`roc.py:50`）替换 binormal，并把真实逐层 `q/c_L` 注入 `TierTopology`（`topology.py:32-44`）——闭式判定代码不变。
- DeviceRouterBench 应把本算法作为**理论可行性判据**（而非路由基线）：在接入任何「置信门控分层」路由前，先用 `κ < 1 - e_q` 判断该架构「是否值得做」，并显式区分「compute cost」与「wide-area RTT」两口径（README §三/§六，§10.1 的多目标未来工作）。