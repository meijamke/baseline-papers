# ConsRoute 4+1 视图（据代码 · implementations/consroute）

> 本文档为 **C. Kruchten 4+1 视图**，**据实现代码**（`implementations/consroute/consroute/`），每个视图 = 视图说明 + Mermaid 图 + 代码依据（`file:line`）。架构方案/架构视图+设计视图见 `plan.md`/`views.md`。

## 逻辑视图（组件/模块结构与职责）

```mermaid
flowchart LR
    subgraph pkg[consroute]
        TY[types.py<br/>Endpoint/Observation/TierOutcome/TrainingSample/RouteDecision]
        EN[encoder.py<br/>QueryRepresenter/HiddenStateRepresenter/HashFeatureRepresenter]
        PR[predictor.py<br/>MLPConsistencyPredictor]
        CL[cluster.py<br/>kmeans/elbow_k]
        OB[objective.py<br/>UtilityScorer/route_tier/cluster_objective]
        TH[thresholds.py<br/>GridSearchOptimizer/BayesianOptimizer]
        RT[router.py<br/>ConsRouteRouter]
        SI[simulator.py<br/>default_endpoints/generate_samples]
    end
    RT --> EN
    RT --> PR
    RT --> CL
    RT --> OB
    RT --> TH
    SI --> TY
```

- `types.py`：`Endpoint`(14)、`Observation`(49)、`TierOutcome`(67)、`TrainingSample`(83)、`RouteDecision`(103)。
- `encoder.py`：`QueryRepresenter`(26)、`HiddenStateRepresenter`(35 忠实路径：读 `Observation.representation`)、`HashFeatureRepresenter`(83 离线回退)。
- `predictor.py`：`MLPConsistencyPredictor`(38)，单隐层 sigmoid MLP，`fit`(75)/`predict`(135)。
- `cluster.py`：`kmeans`(19)、`elbow_k`(82)、`assign_cluster`(111)。
- `objective.py`：`UtilityScorer`(32)、`route_tier`(89)、`cluster_objective`(114)、`cost_of`(84)。
- `thresholds.py`：`GridSearchOptimizer`(31)、`BayesianOptimizer`(121)。
- `router.py`：`ConsRouteRouter`(38)，`fit`(68)、`route`(117)。

## 进程视图（运行时数据流 / 调用链）

```mermaid
sequenceDiagram
    participant R as ConsRouteRouter.fit
    participant P as MLPConsistencyPredictor
    participant K as cluster.kmeans
    participant O as cluster_objective
    participant B as BayesianOptimizer
    R->>R: representer = HiddenStateRepresenter(dim) (77)
    R->>P: fit(reps, ys)  (85)
    P-->>R: scores
    R->>K: elbow_k + kmeans  (93-95)
    K-->>R: centroids, assignments
    R->>O: cluster_objective per cluster (106)
    R->>B: optimizer.optimize(objective) (107)
    B-->>R: (tau1, tau2)
```

- `fit`（`router.py:68`）：拟合 MLP 一致性预测器 → 聚类 → 每簇 BO 学 (τ1,τ2)。
- 路由：`route`（`router.py:117`）→ `representer.encode` → `predictor.predict` → `_assign` 最近质心（`router.py:113`）→ `route_tier`（`objective.py:89`）。
- `route_tier`（`objective.py:89`）：`score >= tau2 → device`，`tau1 <= score < tau2 → edge`，否则 cloud（文档化的隐式分支，README 第五节第 1 条）。
- `cluster_objective`（`objective.py:114`）对每样本 `utility(correctness, latency_ms, cost)` 求和取均值；`cost_of` = `activated_params × n_tokens`（`objective.py:84`）。

## 开发视图（工程组织）

```mermaid
flowchart TB
    subgraph dir[implementations/consroute]
        README[README.md]
        PY[pyproject.toml]
        CONFTEST[conftest.py]
        PKG[consroute/ 8 个模块]
        T[tests/ 4 个测试文件]
    end
```

- 包结构 8 个模块（types/encoder/predictor/cluster/objective/simulator/thresholds/router），见 `README.md` 第 2 节。
- 依赖：**纯 Python 标准库**（`README.md:8`），无第三方依赖。
- 测试组织：`tests/` 4 文件（test_consistency/test_reproducibility/test_router/test_thresholds），共 18 passed（实测）。
- 运行：`cd implementations/consroute && python -m pytest -q`。

## 物理视图（部署）

- **纯离线标准库实现，无真实端/边/云节点**：`README.md` 明言「离线可跑、不依赖网络/真机/付费 API/GPU」。
- 三层由 `default_endpoints()`（`simulator.py:29`）抽象为 device/edge/cloud 三个 `Endpoint`（各带 `activated_params`/`base_latency_ms`/`per_token_latency_ms`，`types.py:14`）。
- 表示层分两路：`HiddenStateRepresenter`（`encoder.py:35`）是**可注入的忠实路径**（真机接 DLM prefill 即用）；`HashFeatureRepresenter`（`encoder.py:83`）是确定性哈希**回退**（非隐状态，仅保证无模型可跑），见 `README.md` 第四节。
- 成本轴：保持 `激活参数 × token`（非 $），换算货币需外部 bench 提供价格（`README.md` 第四节）。

## 场景视图（端到端用例，串联前四视图）

```mermaid
flowchart LR
    A[default_endpoints<br/>simulator.py:29] --> B[generate_samples<br/>simulator.py:46]
    B --> C[ConsRouteRouter.fit<br/>router.py:68]
    C --> D[route<br/>router.py:117]
    D --> E[RouteDecision<br/>tier/consistency/thresholds]
```

主链路（`README.md` 第 3 节 demo）：

1. `default_endpoints()` 得 device/edge/cloud 三端点（`simulator.py:29`）。
2. `generate_samples(endpoints, n, dim, seed)` 生成离线合成拟合数据（`simulator.py:46`）。
3. `ConsRouteRouter(endpoints, n_clusters=3, seed=7).fit(samples)` 离线拟合（`router.py:68`）。
4. `router.route(Observation(query, representation))` 输出 tier/endpoint/consistency/thresholds（`router.py:117`）。
5. 复现性：固定 `seed` 复现同一 (τ1,τ2) 与 tier 选择（`tests/test_reproducibility.py`）。