# BABR 4+1 视图（据代码 · implementations/babr）

> 本文档为 **C. Kruchten 4+1 视图**，**据实现代码**（`implementations/babr/babr/`），每个视图 = 视图说明 + Mermaid 图 + 代码依据（`file:line`）。架构方案/架构视图+设计视图见 `plan.md`/`views.md`。

## 逻辑视图（组件/模块结构与职责）

```mermaid
flowchart LR
    subgraph pkg[babr]
        TY[types.py<br/>Endpoint/Topology/Query/Frame/TopoPolicy]
        TP[topology.py<br/>reachable_states/succ_by_cost]
        CO[cost.py<br/>usd_to_gpu_seconds/human_deferral_cost]
        FE[features.py<br/>agree_col/legal_feats]
        MD[models.py<br/>LogisticRegressor/IsotonicRegressor/RidgeRegressor/CalLogit]
        RS[risk.py<br/>fit_risk_predictors/precompute_p]
        BL[bellman.py<br/>train_dp/simulate/outcome_metrics]
        DU[dual.py<br/>mu_on_boundary/babr_generate/babr_select]
        CE[certify.py<br/>betai/beta_ppf/cp_certificate]
        RU[rules.py<br/>opt_stats/admits/select]
        RT[router.py<br/>BABRRouter.make_split/fit/route]
        SY[synthetic.py<br/>make_topology/make_calibration/make_queries]
    end
    RT --> DU
    DU --> BL
    DU --> CE
    DU --> RU
    BL --> RS --> MD
    BL --> FE
```

- `types.py`：`Endpoint`(20)、`Topology`(35)、`Query`(50)、`Step`(65)、`RouteDecision`(73)、`Frame`(86 列式存储)、`TopoPolicy`(136)。
- `bellman.py`：`train_dp`(32) 反向 Bellman DP + `g_{s→j}` ridge continuation；`simulate`(59) 向量化前向重放；`outcome_metrics`(145)。
- `dual.py`：`mu_on_boundary`(29) 对偶价二分；`babr_generate`(78) Phase 1 边界生成；`babr_select`(125) Phase 2 选择+证书。
- `certify.py`：`betai`(73)、`beta_ppf`(85)、`cp_upper`(117)、`cp_lower`(125)、`cp_certificate`(133)、`tune_delta_split`(147)。
- `rules.py`：`opt_stats`(29)、`admits`(68)、`select`(94)。
- `router.py`：`BABRRouter`(93)、`make_split`(50)、`fit`(142)、`route_many`(178)、`evaluate`(216)。

## 进程视图（运行时数据流 / 调用链）

```mermaid
sequenceDiagram
    participant RT as BABRRouter.fit
    participant RK as risk.fit_risk_predictors
    participant DP as bellman.train_dp
    participant DG as dual.babr_generate
    participant DS as dual.babr_select
    participant CP as certify.cp_certificate
    RT->>RK: fit_risk_predictors(D_fit) (155)
    RK-->>RT: CalLogit per state
    RT->>DG: babr_generate(gen_tr, gen_va) (160)
    DG->>DP: train_dp per (mu,nu) probe
    DG-->>RT: frozen lambda_ba
    RT->>DS: babr_select(lambda_ba, frames) (163)
    DS->>DP: train_dp on full D_fit + simulate D_opt
    DS->>CP: cp_certificate on D_cert
    CP-->>RT: cert_pass / U / L
```

- `fit`（`router.py:142`）把标定集四分割（fit/opt/cert/test，`make_split` 50），拟合风险预测器，跑两阶段对偶搜索。
- `train_dp`（`bellman.py:32`）按 `reachable_states` 最长优先（逆拓扑）递推 `V_s = min(Q_commit, Q_defer, min_j[c_j + g(Xs)])`；`Q_commit = μ(p_s−α)−ν`、`Q_defer = h`（`bellman.py:40-55`）。
- `simulate`（`bellman.py:59`）前向重放，commit 付入场成本、escalation 付 `COST[j]`、defer 付 `h`；`argmin` 列序 tie-break。
- `babr_select`（`dual.py:125`）用动作向量 md5 去重（`dual.py:133`），选最小成本可准入，`D_cert` 上一次 CP 证书。
- 路由：`route_many`（`router.py:178`）→ `simulate` → `_steps_from_path`(201) 解析 commit/continue/defer 步与最终 endpoint/human。

## 开发视图（工程组织）

```mermaid
flowchart TB
    subgraph dir[implementations/babr]
        README[README.md]
        PY[pyproject.toml]
        CONFTEST[conftest.py]
        PKG[babr/ 12 个模块]
        T[tests/ 8 个测试文件]
    end
```

- 包结构 12 个模块（types/topology/cost/features/models/risk/bellman/dual/certify/rules/router/synthetic），见 `README.md`。
- 依赖：**仅 numpy**（`README.md:24`）；纯 numpy 重写 L2 logistic + isotonic 校准、StandardScaler+Ridge continuation、CP 区间、widthcap 准入（`README.md` 第四节第 1 条）。
- 测试组织：`tests/` 8 文件（test_bellman/test_certify/test_cost/test_models/test_router/test_rules/test_topology），共 42 passed（实测）。
- 运行：`cd implementations/babr && python -m pytest`。

## 物理视图（部署）

- **纯离线 numpy 库，无真实模型调用/计费 API**：`types.py:4-8` 明言 router 从不与真实模型/计费 API 通信，调用方注入观测信号（置信特征 + 离线正确性标签）。
- 端/云/人由 `Endpoint`（`types.py:20`，`kind ∈ {local, cloud, human}`）与 `Cost` 台账（`cost.py`）抽象；轨迹成本单位 = A10 等值 GPU-seconds（`types.py:23-26`、`cost.py`）。
- 拓扑 `T3_3B_14B_70B_GPT`（local chain + cloud backstop + human sink）在 `topology.py`/`synthetic.py:47` 构造；`COST["GPT"]` 与 `r_A10` 换算见 `cost.py`。
- 延迟：论文缺失，代码**不建模延迟**（`README.md` 第四节第 3 条）。

## 场景视图（端到端用例，串联前四视图）

```mermaid
flowchart LR
    A[make_calibration<br/>synthetic.py:105] --> B[BABRRouter.fit<br/>router.py:142]
    B --> C[route_many<br/>router.py:178]
    B --> E[evaluate<br/>router.py:216]
    C --> D[RouteDecision<br/>commit/continue/defer + trajectory_cost]
```

主链路（`README.md` 第五节用法）：

1. `make_calibration(n, seed)` 生成带噪置信合成标定集（`synthetic.py:105`）。
2. `BABRRouter(alpha, kappa, h_ratio, seed).fit(...)` 离线拟合（`router.py:142`）。
3. `route_many(queries)` 输出每查询 commit/continue/defer 轨迹与最终 endpoint/human（`router.py:178`）。
4. `router.result_["cert_pass"/"cert_U"/"cert_L"]` 读证书（`Router.py` README 示例）。
5. 复现性：固定 `seed` + 同一标定集 → 同一分割、风险预测器、策略、轨迹（`README.md` 最后一节；`tests/test_router.py::test_seed_reproduces_trajectories`）。