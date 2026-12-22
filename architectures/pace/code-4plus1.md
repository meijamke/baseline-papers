# PACE 4+1 视图（据代码 · implementations/pace）

> 本文档为 **C. Kruchten 4+1 视图**，**据实现代码**（`implementations/pace/pace/`），每个视图 = 视图说明 + Mermaid 图 + 代码依据（`file:line`）。架构方案/架构视图+设计视图见 `plan.md`/`views.md`。

## 逻辑视图（组件/模块结构与职责）

```mermaid
flowchart LR
    subgraph pkg[pace]
        TY[types.py<br/>Level/Endpoint/RequestSignal/Thresholds/RoutingDecision]
        LA[latency.py<br/>path_latency/ptfr/perceived_latency/coverage/constraints_satisfied]
        LO[load.py<br/>LoadMonitor.observe_ttft/observe_arrival/load_index]
        TH[thresholds.py<br/>adaptive_thresholds/SteadyStateGate/ThresholdController]
        FI[filler.py<br/>Filler/FillerController.launch/budget]
        SC[scores.py<br/>ScoreProvider/HashingScoreProvider]
        CA[cache.py<br/>VolatilityClassifier/SemanticCache]
        RT[router.py<br/>PaceRouter.route/_cascade/_select]
        DA[data.py<br/>default_endpoints/make_synthetic_requests]
        CL[cli.py<br/>main]
    end
    RT --> LO
    RT --> TH
    RT --> FI
    RT --> LA
    TH --> LO
    FI --> SC
```

- `latency.py`：式(1)–(4)——`path_latency`(26)、`ptfr`(40)、`perceived_latency`(45)、`coverage`(52)、`constraints_satisfied`(64)。
- `load.py`：式(5)–(6)——`LoadMonitor`(29)、`observe_ttft`(58)、`observe_arrival`(63)、`load_index`(78)。
- `thresholds.py`：式(7)–(8) + 门控——`adaptive_thresholds`(36)、`SteadyStateGate`(72)、`ThresholdController`(134)。
- `filler.py`：式(9)–(10)——`FillerController`(63)、`inst_prob`(70)、`launch`(77)、`budget`(81)。
- `cache.py`：式(11)——`LexicalVolatilityClassifier`(35)、`SemanticCache`(50)。
- `router.py`：`PaceRouter`(20)、`route`(34)、`_cascade`(93)、`_select`(101)。

## 进程视图（运行时数据流 / 调用链）

```mermaid
sequenceDiagram
    participant R as PaceRouter.route
    participant L as LoadMonitor
    participant T as ThresholdController
    participant F as FillerController
    participant LA as latency
    R->>L: observe_arrival(now) + load_index (46-47)
    L-->>R: lambda
    R->>T: current(now, lambda) (51)
    T-->>R: Thresholds (adaptive|static)
    R->>R: _cascade(request, th) (54)
    R->>F: launch() + budget(ttft_hat, elapsed) (62-63)
    R->>LA: path_latency + perceived_latency (69-77)
    R->>F: record_path(instant) (66)
    R-->>C: RoutingDecision
```

- `route`（`router.py:34`）按序：观测到达 → 负载指数（Eq.6）→ 阈值（Eq.7/8 + 门控）→ 三级级联 → filler 启动/预算（Eq.9/10）→ 延迟（Eq.1/2）。
- `_cascade`（`router.py:93`）：`cache_score >= θ_cache → CACHE`；`retrieval_score >= θ_direct → RETRIEVAL`；否则 `LLM`。
- filler **先于路径结果**启动（`router.py:62-63`），`shown = s and level is LLM`（`router.py:65`）——命中即时路径即取消展示。
- `SteadyStateGate`（`thresholds.py:72`）按 60s 窗统计（rate 突变 / CV>0.25 / |Δλ|>0.05）触发 adaptive，hold=10 窗后转 static。

## 开发视图（工程组织）

```mermaid
flowchart TB
    subgraph dir[implementations/pace]
        README[README.md]
        PY[pyproject.toml]
        PKG[pace/ 11 个模块]
        T[tests/ 6 个测试文件]
    end
```

- 包结构 11 个模块（types/latency/load/thresholds/filler/scores/cache/router/data/cli/__init__），见 `README.md` 第 5 节。
- 依赖：**仅标准库**（`README.md:115`），测试用 pytest。
- 测试组织：`tests/` 6 文件（test_thresholds/test_router/test_filler/test_latency/test_cache/test_reproducibility），共 33 passed（实测）。
- 运行：`cd implementations/pace && python -m pytest`；演示 `python -m pace.cli`。

## 物理视图（部署）

- **纯离线标准库实现，无真实服务/云/向量库**：`README.md` 明言「离线可跑，不依赖网络、真机、付费 API 或 GPU」。
- 三级 endpoint 由 `default_endpoints()`（`data.py:17`）抽象为 L0 edge-cache / L1 edge-retrieval / L2 cloud-llm；`Endpoint.cost_tokens` 作式(4) 约束项（由 bench 侧定价映射 $，`README.md` 第 2 节）。
- 三个离线替身均为注入点：`ScoreProvider`（`scores.py:21`，默认 `HashingScoreProvider`）、`Filler`（`filler.py:27`，默认 `ConstantFiller(0.4)`）、`LoadMonitor`（`load.py:29`，外部喂真实 TTFT/时间戳）。
- 无真实 LLM/judge → 不计算真实 Q/C，只保留 `constraints_satisfied`（`latency.py:64`）供 bench 注入真实值（`README.md` 第三节）。

## 场景视图（端到端用例，串联前四视图）

```mermaid
flowchart LR
    A[default_endpoints<br/>data.py:17] --> B[make_synthetic_requests<br/>data.py:49]
    B --> C[PaceRouter.route<br/>router.py:34]
    C --> D[RoutingDecision<br/>level/filler/budget/PL]
```

主链路（`README.md` 第 2 节 demo）：

1. `PaceRouter()` 组装 `LoadMonitor + ThresholdController + FillerController`（`router.py:23`）。
2. `default_endpoints()` 得 L0/L1/L2 三端点（`data.py:17`）。
3. `router.route(RequestSignal(query, cache_score, retrieval_score, elapsed_s), eps, now=...)`（`router.py:34`）。
4. 输出 `level`/`endpoint`/`filler_launched`/`waiting_budget_s`/`perceived_latency_s`。
5. 复现性：路由核心无随机性，随机只在输入生成（`random.Random(seed)` 本地实例），固定 seed + 相同输入 → 相同层级/filler 决策（`tests/test_reproducibility.py`）。