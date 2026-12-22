# Hybrid-LLM 4+1 视图（据代码 · implementations/hybrid-llm）

> 本文档为 **C. Kruchten 4+1 视图**，**据实现代码**（`implementations/hybrid-llm/hybrid_llm/`），每个视图 = 视图说明 + Mermaid 图 + 代码依据（`file:line`）。
> 架构方案（据论文）/ 架构视图+设计视图（据架构方案）见 `plan.md` / `views.md`。

## 逻辑视图（组件/模块结构与职责）

```mermaid
flowchart LR
    subgraph pkg[hybrid_llm]
        M[models.py<br/>Endpoint/Observation/RouteDecision]
        F[features.py<br/>FeatureExtractor 接口<br/>+ HashingNgramFeatures]
        Q[quality.py<br/>QualityScorer 接口<br/>+ SyntheticQualityScorer]
        LB[labels.py<br/>三种标签 + t* 网格搜索]
        R[router.py<br/>Router 接口 + LogisticRouter]
        RT[routing.py<br/>route / route_batch / sweep_thresholds]
        SY[synthetic.py<br/>合成数据 + 默认候选]
    end
    RT --> R
    R --> F
    R --> M
    LB --> Q
    RT --> LB
    RT --> Q
    R --> SY
```

- `models.py`：数据模型 `Endpoint`（15）、`Observation`（32）、`RouteDecision`（39）。
- `features.py`：`FeatureExtractor` Protocol（16）为**编码器扩展点**；`HashingNgramFeatures`（26）是离线替身（字符 n-gram 哈希嵌入，`extract` 47）。
- `quality.py`：`QualityScorer` Protocol（16）为**质量打分扩展点**；`SyntheticQualityScorer`（45）是 BART score 的词法代理。
- `labels.py`：`deterministic_labels`（41）、`probabilistic_labels`（71）、`transformed_labels`（79）、`select_transform_threshold`（110）。
- `router.py`：`Router` Protocol（17）+ `LogisticRouter`（28，线性逻辑回归头；`score` 45、`fit` 54）。
- `routing.py`：`route`（20，`score > threshold → small`）、`sweep_thresholds`（58，cost advantage 曲线）。
- `synthetic.py`：`make_synthetic_data`（74）、`make_default_candidates`（115）。

## 进程视图（运行时数据流 / 调用链）

```mermaid
sequenceDiagram
    participant C as caller
    participant RT as routing.route
    participant R as LogisticRouter
    participant F as FeatureExtractor
    C->>RT: route(query, candidates, router, threshold)
    RT->>RT: _pick_endpoints (12)
    RT->>R: score(query) (28)
    R->>F: extract(query) (48)
    F-->>R: feature vector
    R-->>RT: sigmoid score
    RT-->>C: RouteDecision(endpoint=small|large)
```

- 前向：`route` → `router.score` → `extractor.extract` → sigmoid → 阈值比较（`routing.py:20-36`；`router.py:45-52`）。
- 训练：`LogisticRouter.fit`（`router.py:54-88`）全批量 BCE 梯度下降，`epochs=300`、`lr=0.5`。
- `sweep_thresholds`（`routing.py:58-112`）对每个阈值重放路由，输出 `cost_advantage = n_small/n`（`routing.py:108`）。
- 随机性全部注入（`random.Random(seed)`），确定性可复现。

## 开发视图（工程组织）

```mermaid
flowchart TB
    subgraph dir[implementations/hybrid-llm]
        README[README.md]
        PY[pyproject.toml]
        PKG[hybrid_llm/ 8 个模块]
        T[tests/ 4 个测试文件]
    end
    PKG --- README
    PKG --- PY
```

- 包结构 8 个模块（`__init__/models/features/quality/labels/router/routing/synthetic.py`），见 `README.md` 第七节目录树。
- **纯标准库**（`README.md:70` "无第三方依赖（仅标准库）"；`router.py:11` 仅 `math/random/typing`）。
- 测试组织：`tests/test_labels.py`、`test_router.py`、`test_routing.py`、`test_sweep.py`；`pyproject.toml` 声明 pytest 配置。
- 运行：`cd implementations/hybrid-llm && python -m pytest`（20 passed，实测）。

## 物理视图（部署）

- **纯离线库，无真实部署节点**：`README.md` 明言「离线、纯 Python、可测试复现」；编码器/质量打分均为可注入接口（`features.py:16`、`quality.py:16`）。
- 端/云映射由 `Endpoint` 承载：`models.py` 的 `Endpoint` 带 `tier`（`small`/`large`）与可选 `cost_per_token`/`seconds_per_step`（`models.py:15`）——后两者**仅报告，不参与路由决策**（`README.md` 第六节）。
- 论文的端/云部署（edge 小模型 + cloud API）在代码里由 `make_default_candidates`（`synthetic.py:115`）抽象为两个候选 endpoint；`_pick_endpoints`（`routing.py:12`）要求恰好一个 small + 一个 large。

## 场景视图（端到端用例，串联前四视图）

```mermaid
flowchart LR
    A[make_synthetic_data<br/>synthetic.py:74] --> B[deterministic_labels<br/>labels.py:41]
    B --> C[LogisticRouter.fit<br/>router.py:54]
    C --> D[route<br/>routing.py:20]
    C --> E[sweep_thresholds<br/>routing.py:58]
```

主链路（`README.md` 第三节 demo）：

1. `make_synthetic_data(n, seed)` 生成合成 query/响应/参考（`synthetic.py:74`）。
2. `SyntheticQualityScorer.quality` 打分 → `deterministic_labels` 构造标签（`quality.py:45`、`labels.py:41`）。
3. `LogisticRouter.fit` 训练（`router.py:54`）。
4. `route(query, candidates, router, threshold)` 选 small/large（`routing.py:20`）。
5. `sweep_thresholds` 得 cost advantage 曲线（`routing.py:58`）。

复现性：固定 `seed` 复现同一路由决策（`README.md` 第五节；`tests/test_router.py`）。