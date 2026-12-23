# Feasibility-Condition 4+1 视图（据代码 · implementations/feasibility-condition）

> 本文档为 **C. Kruchten 4+1 视图**，**据实现代码**（`implementations/feasibility-condition/feasibility_condition/`），每个视图 = 视图说明 + Mermaid 图 + 代码依据（`file:line`）。架构方案/架构视图+设计视图见 `plan.md`/`views.md`。
> 论文是 **position paper**（§1 明言不实现不评估、无代码无数据集），本目录为「论文复现（本地参考实现）」：把 §6 闭式条件原样实现为计算器，以参数扫描 + 合成验证覆盖「理论模型」层面（`README.md:10-13`）。

## 逻辑视图（组件/模块结构与职责）

```mermaid
flowchart LR
    subgraph pkg[feasibility_condition]
        MD[models.py<br/>Workload/CostModel/OperatingPoint + 校验]
        CD[condition.py<br/>式(1)-(9)/命题1/三段划分/evaluate]
        RC[roc.py<br/>Diagonal/Perfect/BinormalROC/min_escalation_for_quality]
        SW[sweep.py<br/>sweep_kappa/boundary_curve/feasible_grid]
        TP[topology.py<br/>TierTopology/chain_feasibility/accepts]
        SY[synthetic.py<br/>make_synthetic_queries/brute_force_min_escalation]
        OF[offline.py<br/>run_demo]
    end
    MD --> CD
    RC --> CD
    MD --> RC
    CD --> SW
    CD --> TP
    RC --> TP
    SY --> RC
    SW --> OF
    TP --> OF
```

- `models.py`：契约——`Workload`(`models.py:21`)、`CostModel`(66)、`OperatingPoint`(92)。
- `condition.py`：闭式——`escalation_rate`(29)、`cascade_error`(39)、`cost_feasible`(53)、`quality_feasible`(58)、`kappa_floor`(78)、`kappa_ceil`(86)、`feasible`(99)、`sample_budget_floor`(104)、`Regime`(117)、`classify`(149)、`evaluate`(181)。
- `roc.py`：`phi`(26)、`DiagonalROC`(57)、`PerfectROC`(71)、`BinormalROC`(84)、`min_escalation_for_quality`(114)。
- `sweep.py`：`sweep_kappa`(38)、`boundary_curve`(65)、`feasible_grid`(86)。
- `topology.py`：`ForwardTier`(32)、`TierTopology`(47，`chain_feasibility`(101)、`chain_boundary`(124)、`accepts`(147))、`make_default_topology`(152)。
- `synthetic.py`：`make_synthetic_queries`(49)、`empirical_operating_point`(71)、`brute_force_min_escalation`(111)。
- `offline.py`：`run_demo`(`offline.py:42`)。

## 进程视图（运行时数据流 / 调用链）

```mermaid
sequenceDiagram
    participant O as offline.run_demo
    participant CD as condition
    participant RC as roc
    participant SW as sweep
    participant TP as topology
    O->>CD: kappa_floor / kappa_ceil / e_q_signal_free / e_q_perfect
    O->>CD: sample_budget_floor/ceil (ρ=30)
    O->>CD: classify(k, w) for κ in scan
    O->>SW: boundary_curve(w, a in signal_scan)
    O->>RC: min_escalation_for_quality(w, signal_roc(a))
    O->>TP: chain_feasibility(DiagonalROC())
    O-->>O: _fmt_table(DemoResult)
```

- 闭式阈值：`run_demo`(`offline.py:42`) 直接算 `kappa_floor`/`kappa_ceil`(`offline.py:46-47`) 与 `e_q_signal_free`/`e_q_perfect`(`offline.py:48-49`)。
- κ 三段：`classify`(`condition.py:149`) 对 `[0.01,0.03,0.057,0.15,0.4,0.65,0.8]` 扫描（`offline.py:56-57`）。
- 边界：`boundary_curve`(`sweep.py:65`) 沿 `a∈[0,0.5,1,1.5,2,3]` 取 `κ*=1−e_q(a)`（`offline.py:59-60`）。
- 拓扑：`make_default_topology`(`topology.py:152`) → `chain_feasibility(DiagonalROC())`（`offline.py:62-65`）。

## 开发视图（工程组织）

```mermaid
flowchart TB
    subgraph dir[implementations/feasibility-condition]
        README[README.md]
        PY[pyproject.toml]
        PKG[feasibility_condition/ 8 个模块]
        T[tests/ 6 个测试文件]
    end
```

- 依赖**仅标准库**，Python ≥ 3.9 + pytest（README §四）。
- 测试：`tests/` 6 文件（condition/roc/sweep/topology/synthetic/offline），README §四标注 `pytest -q` 61 个单测（离线确定性）。
- 运行：`python -m feasibility_condition`（`__main__.py` → `offline.main`）。

## 物理视图（部署）

- **无真实部署/无模型**：这是纯数值计算器，`Workload`/`CostModel`/`OperatingPoint` 全是注入参数，无 LLM 推理、无 GPU、无 API（README §六）。
- 论文为 position paper，无代码无数据集，本目录是 §6 闭式条件的计算器复现。（README §三）
- 阈值路由 `accepts(conf, θ)`(`topology.py:147`) 是「本地接受」的抽象判定，接真实系统只需提供置信信号 conf。

## 场景视图（端到端用例，串联前四视图）

```mermaid
flowchart LR
    A[Workload q=0.6 u=0.05 δ=0.02<br/>models.py:21] --> B[kappa_floor/kappa_ceil<br/>condition.py:78/86]
    B --> C[classify κ 三段<br/>condition.py:149]
    C --> D[boundary_curve a 扫描<br/>sweep.py:65]
    D --> E[make_default_topology + chain_feasibility<br/>topology.py:152/101]
    E --> F[run_demo 汇总<br/>offline.py:42]
```

主链路（`offline.run_demo`，`offline.py:42`）：

1. `Workload(q=0.6, u=0.05, delta=0.02)`（§6.5 worked point）→ `kappa_floor/ceil` 复现 0.0571/0.6526（`offline.py:44-47`）。
2. `classify` 沿 κ 轴给出 unconditional/conditional/impossible 三段（`offline.py:56-57`）。
3. `boundary_curve` 沿判别强度 a 给出 `κ*(a)=1−e_q(a)`（`offline.py:59-60`）。
4. `make_default_topology`（local/edge/regional → datacenter）的对角信号逐 seam 判定（`offline.py:62-65`）。
5. demo 固定种子无随机，两次运行严格相等（`offline.py:23-25`）；worked point 数值与论文 §6.5 逐字可复现（README §六）。