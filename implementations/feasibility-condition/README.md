# Feasibility-Condition 置信门控分层推理可行性条件（arXiv 2611.05394）离线复现实现

本目录是论文 *A Feasibility Condition for Confidence-Gated Tiered LLM Inference*
（arXiv 2611.05394，§3.4 综合分 12 · 第 12）**闭式可行性条件计算器 + ROC 操作点
参数扫描 + 三层拓扑判定**的离线、纯 Python、仅标准库、可测试复现。它是
`DeviceRouterBench` 基线之一（issue #74，P1 待办第 7 顺位），范式为**置信门控分层
推理「何时值得做」**：local / edge / regional 三层前向链 + datacenter 后盾，路由
机制＝对前向模型置信信号设阈值（selective prediction / learning-to-defer）。

> 论文是 **position paper**，§1 明言不实现不评估（*"We do not implement or evaluate
> that architecture here."*，见 `notes/2611.05394-Feasibility-Condition.md`），无代码、
> 无数据集、无数值实验。故本目录为**论文复现（本地参考实现）**：把 §6 的闭式条件
> 原样实现为计算器，再以**参数扫描 + 合成验证**覆盖「理论模型」层面，不是实验复跑。

## 一、算法要点（对应论文，逐项引 `notes/2611.05394-Feasibility-Condition.md`）

- **二元检验**：路由决策抽象为 ROC 操作点 `(f, s)`——灵敏度
  `s = Pr(escalate | forward model wrong)`、误升级率
  `f = Pr(escalate | forward model correct)`；升级率
  `e = s(1-q) + f·q`（式(1)）。
- **架构成本比**：`κ = c_L / c_D`（式(2)），分离本地前向代价与升级代价。
- **两条约束**：成本 `c_L + e·c_D < c_D ⟺ e < 1-κ`（式(3)）；质量（级联误差）
  `E_cascade = (1-q)(1-s) + u·e ≤ u + δ`（式(4)/(5)）。
- **可行性条件（命题 1，式(6)）**：存在同时满足 (3)(5) 的操作点 ⟺ `κ < 1 - e_q`，
  其中 `e_q` 是满足质量约束的最小升级率。夹在两个闭式阈值之间：
  - 信号无关下界 `κ*_floor = δ/[(1-q)-u]`（推论 1，式(7)）：`κ < κ*_floor` 时任何
    信号都可行（可行性无条件）；
  - 完美信号上界 `κ*_ceil = 1 - [(1-q)-u-δ]/(1-u)`（推论 2，式(8)）：`κ ≥ κ*_ceil`
    时连完美判别信号都不可行。
- **三层拓扑 + 阈值路由**：local / edge / regional 前向层 + datacenter 后盾；查询在
  能接受它的最低层被解决，否则升级。论文只证明**两层级**命题 1，多层级链是 §10.1
  的**组合论证**（"each seam in a chain is a two-tier decision subject to its own
  instance of Proposition 1"），本实现按「每个 seam 一个两层级实例、链可行 ⟺ 所有
  seam 可行」合成（详见 §六 fidelity 边界）。
- **自一致性样本预算**：`N* = δ/(κ[(1-q)-u])`（式(9)）——健壮信号（self-consistency）
  使 `c_L → N·c_L`、`κ → N·κ`，故可承受的样本预算受 κ 约束。

## 二、输入输出契约（可注入接口）

工单约定：**可注入参数（κ、误差容忍 δ、ROC 工作点）+ 三层拓扑 → 可行性判定 /
边界曲线**；参数扫描 + 合成验证。对应结构：

| 论文/工单概念 | 本实现 | 说明 |
|---|---|---|
| workload（q, u, δ） | `Workload(q, u, delta)` | q 前向准确率、u 后盾误差、δ 容忍超额误差；构造时校验非退化区 `0<δ<(1-q)-u`（§6.1） |
| 架构成本比 κ | `CostModel(c_L, c_D).kappa` | `κ = c_L/c_D`（式(2)） |
| ROC 操作点 (f,s) | `OperatingPoint(f, s)` | 校验 `0≤f,s≤1` 且 `s≥f`（ROC 在对角之上） |
| ROC 曲线 | `DiagonalROC` / `PerfectROC` / `BinormalROC(a,b)` | `BinormalROC.sensitivity(f) = Φ(a+b·Φ⁻¹(f))`（§10.1 点名的参数化） |
| 升级率/级联误差 | `escalation_rate` / `cascade_error` | 式(1) / 式(4) |
| 可行性判定 | `feasible(κ, e_q)` + `classify(κ, w)` | 命题 1（式(6)）+ 三段划分（无条件/条件/不可能） |
| 最小升级率 e_q | `min_escalation_for_quality(w, roc)` | 扫描 ROC 取满足质量的最小 e |
| 边界曲线 | `boundary_curve(w, a 序列)` / `sweep_kappa` / `feasible_grid` | `κ* = 1 - e_q(a)`；κ 轴三段；可行格点 |
| 三层拓扑 | `TierTopology` + `ForwardTier` + `make_default_topology()` | 每 seam 一个两层级命题 1 实例；`chain_feasible` / `chain_boundary` |
| 阈值路由 | `TierTopology.accepts(conf, θ)` + `route_score` | `conf ≥ θ` 本地解决，否则升级 |
| 合成验证 | `make_synthetic_queries` / `empirical_operating_point` / `brute_force_min_escalation` | 双正态信号模型，暴力阈值扫描 vs 闭式判定 |

```python
from feasibility_condition import (
    Workload, CostModel, OperatingPoint, evaluate,
    kappa_floor, kappa_ceil, feasible, classify,
    min_escalation_for_quality, BinormalROC, boundary_curve,
    make_default_topology, DiagonalROC,
)

w = Workload(q=0.6, u=0.05, delta=0.02)          # §6.5 worked point
print(kappa_floor(w), kappa_ceil(w))             # 0.0571… 0.6526…（≈0.057 / 0.65）

# 命题 1 在给定 ROC 下的判定
e_q = min_escalation_for_quality(w, BinormalROC(a=1.0))
print(feasible(0.2, e_q))                        # True（κ=0.2 < 1-e_q≈0.237）

# 三层拓扑逐 seam 判定
topo = make_default_topology()
for v in topo.chain_feasibility(DiagonalROC()):
    print(v.tier.name, v.kappa, v.feasible)      # local True · edge/regional False
```

## 三、质量 / 成本 / 延迟口径（逐字引原文）

口径判定与 `notes/2611.05394-Feasibility-Condition.md`、`成本延迟口径辨析.md` 一致：

- **质量**（笔记原文）：*「级联误差 `E_cascade = (1-q)(1-s) + u·[qf + (1-q)s] =
  (1-q)(1-s) + u·e`，约束 `(1-q)(1-s) + u·e ≤ u + δ`（§6.1，式(4)/(5)）」*。即
  级联误差率不超过后盾基线误差 `u` 加容忍超额误差 `δ`（误差率/准确率，
  selective-prediction 风险-覆盖口径）；判据＝误差率阈值，无具体数据集。
- **成本**（§2.4 原文）：*"Let c_L be the marginal cost of resolving a query on the
  forward tier and c_D the marginal cost of an escalation to the backstop, both in the
  operator's binding currency (money, energy, or throughput). We define the architecture
  cost ratio κ = c_L/c_D, (2)"*。＝ **复合（抽象"边际成本"标量）**，绑定货币可为
  money/energy/throughput，未具体化为 $/token、FLOPs、J 或内存。
- **延迟**（§10.1 原文）：*"Cost is a single scalar, and latency is folded into it."*、
  *"The ratio κ collapses money, energy, throughput, and latency into one number."*。
  延迟三选一 = **B 并入成本**（延迟被折叠进成本标量 κ，不是独立轴）。

**帕累托维度**：质量（误差率/准确率）× 成本（κ 标量，成本内已折叠延迟）**二维**。
论文明言单标量 κ 无法同时刻画 compute cost 与 wide-area round-trip latency 的独立
权衡，多目标版本留作未来工作（§10.1、§12）。故本实现**不提供**独立延迟轴，如实
反映「质量-成本」二维（成本内含延迟）。

## 四、运行与测试

无第三方依赖（仅标准库）。需要 Python ≥ 3.9 与 pytest。

```bash
cd implementations/feasibility-condition
python -m pytest -q          # 61 个单测（契约级，离线确定性）
python -m feasibility_condition   # 端到端 demo（worked point + κ 三段 + 边界曲线 + 三层拓扑）
```

demo 示例输出（固定种子可复现）：

```
worked point q=0.6, u=0.05, δ=0.02：
  κ*_floor = δ/[(1-q)-u] = 0.0571（≈ 0.057，§6.5）
  κ*_ceil  = 1 - [(1-q)-u-δ]/(1-u) = 0.6526（≈ 0.65，§6.5）
  对角信号 e_q = 0.9429（≈ 0.94，§6.3）
  完美信号 e_q = 0.3474
  样本预算（ρ=30）：下界 N* = 1.71（≈ 1.7），上极值 N < 19.58（≈ 19.6，§6.4）

κ 轴三段划分（§6.3）：
  κ=0.01  → unconditional
  κ=0.057 → unconditional
  κ=0.15  → conditional
  κ=0.65  → conditional
  κ=0.8   → impossible

边界曲线 κ*(a) = 1 - e_q(a)（Fig 2，a=判别强度）：
  a=0.0 → κ*=0.0570   a=1.0 → κ*=0.2368   a=2.0 → κ*=0.5183   a=3.0 → κ*=0.6328

三层拓扑（local/edge/regional → datacenter），对角信号下逐 seam 判定：
  local → feasible   edge → infeasible   regional → infeasible
```

可见：κ 低于 floor 无条件可行、高于 ceil 绝对不可能、中间取决于信号质量；信号越强
（a 越大）边界 κ* 越高；三层链里最弱的 local 层是绑定 seam。

## 五、复现性

全部随机性来自显式种子（`make_synthetic_queries(seed=...)`）；其余计算（闭式阈值、
ROC 扫描、拓扑判定）均无随机性。固定种子即完全可复现（单测
`test_queries_reproducible_with_seed`、`test_run_demo_is_deterministic` 覆盖）。
`run_demo()` 无随机性，两次运行结果严格相等。

## 六、fidelity 边界（务必读，诚实标注）

本实现是论文的**结构复现（理论模型 + 参数扫描）**，不是论文实验的复跑——论文
本身**无实验、无代码、无数据集**（§1 明言不实现不评估，仅 §6.5/§8.3 给数值示例与
未来工作验证协议）。逐项对照，均为**显式标注、不伪造**：

| 论文成分 | 论文原状 | 本实现 | 边界说明 |
|---|---|---|---|
| 可行性条件 `κ<1-e_q`（命题 1） | 闭式推导（式(6)） | `feasible()` / `min_escalation_for_quality()` 逐式实现 | **逐字保留**；`test_worked_point_matches_paper` 校验 §6.5 数值 0.057/0.65。 |
| 上下界 κ\*_floor / κ\*_ceil | 闭式（式(7)/(8)） | `kappa_floor()` / `kappa_ceil()` | **逐字保留**。 |
| 一般 ROC 的 e_q 中间曲线 | §10.1 明言**未封闭求解**（"defined operationally"，需自备 ROC 参数化） | `BinormalROC`（§10.1 点名的例子）+ 数值扫描取最小 e | 参数化是**本实现的选择**，非论文指定；对角/完美两端由扫描复现闭式值（`test_roc.py` 校验）。 |
| 三层链（local/edge/regional+DC） | §10.1 仅给**组合论证**，未证明多层级（"We do not prove the multi-tier case"，conf. moderate） | `TierTopology`：每 seam 一个两层级实例，链可行 ⟺ 所有 seam 可行 | 是论文的**组合论证**，不是论文证明；不引入跨层交互。 |
| 质量 q / 成本 κ 数值 | 仅 §6.5 给示例 q=0.6, u=0.05, δ=0.02, ρ=30 | `Workload` 可注入；`make_default_topology` 用文档化示例值 | q=0.6/u=0.05/δ=0.02 **引论文示例**；三层各自的 q（0.60/0.70/0.80）与 c_L 是**文档化示例**，论文未给逐层数值。 |
| 阈值路由的置信信号 | 抽象为二元检验（f,s），无具体信号数据 | `make_synthetic_queries`（双正态信号，a 控制判别强度） | 合成数据仅验证「ROC ↔ 阈值路由」对齐与命题 1 自洽（`test_synthetic.py`），非真实模型置信。 |
| 延迟 | 折叠进 κ（§10.1） | 未实现独立延迟轴 | 如实反映「质量-成本」二维、成本内含延迟。 |

**因此：本实现产出的 κ\* 阈值、e_q、边界曲线与论文 §6.5 的 worked point（0.057 /
0.65）逐字可复现，但三层拓扑的逐层数值是文档化示例、一般 ROC 的中间曲线是本实现
选择的 binormal 参数化——这两处是显式降级/选择，不可当作论文实验结果。**

另需如实标注的论文自身存疑点（引自笔记）：① 单作者独立预印本、无同行评审；② 仅
两层级（单一 seam），多层级链未证明；③ 成本具体单位（$/token / FLOPs / J / 内存）
未定义，仅抽象 "marginal cost" + "binding currency"；④ 延迟无独立定义、无式子，
仅被折叠进 κ；⑤ 仅覆盖 generate-then-judge 级联，predictive router 明确排除（§10.1）；
⑥ 路由 ROC 中段（e_q 中间曲线）未封闭求解，只给上下界（§10.1）。

## 七、目录结构

```
implementations/feasibility-condition/
├── pyproject.toml                    # 包 feasibility-condition；deps 无（仅标准库）；test=pytest
├── README.md                         # 本说明（含 fidelity 边界）
├── .gitignore
├── feasibility_condition/
│   ├── __init__.py                   # 公共 API
│   ├── __main__.py                   # python -m feasibility_condition 入口
│   ├── models.py                     # 可注入接口契约（Workload/CostModel/OperatingPoint + 校验）
│   ├── condition.py                  # 闭式可行性条件计算器（式(1)–(9)、命题 1、三段划分）
│   ├── roc.py                        # ROC 参数化（对角/完美/双正态）+ e_q 扫描
│   ├── sweep.py                      # κ 扫描 / 边界曲线 / 可行格点
│   ├── topology.py                   # 三层拓扑 + 逐 seam 判定 + 链边界 + 阈值路由
│   ├── synthetic.py                  # 合成查询（双正态信号）+ 暴力阈值扫描验证
│   └── offline.py                    # 端到端离线 demo
└── tests/
    ├── test_condition.py             # 式(1)–(9)/命题 1/三段划分/worked point
    ├── test_roc.py                   # Φ/Φ⁻¹、三种 ROC、e_q 扫描复现闭式值
    ├── test_sweep.py                 # κ 扫描/边界曲线/可行格点
    ├── test_topology.py              # 三层拓扑/逐 seam/链边界/阈值路由
    ├── test_synthetic.py             # 合成验证：ROC↔阈值路由对齐、暴力 vs 闭式
    └── test_offline.py               # demo 确定性/worked point
```

依赖仅标准库；可选 `pytest` 跑单测。