# Self-REF 4+1 视图（据代码 · implementations/self-ref）

> 本文档为 **C. Kruchten 4+1 视图**，**据实现代码**（`implementations/self-ref/self_ref/`），每个视图 = 视图说明 + Mermaid 图 + 代码依据（`file:line`）。
> 架构方案（据论文）/ 架构视图+设计视图（据架构方案）见 `plan.md` / `views.md`。

## 逻辑视图（组件/模块结构与职责）

```mermaid
flowchart LR
    subgraph pkg[self_ref]
        M[models.py<br/>Endpoint/Observation/RouteDecision]
        F[features.py<br/>FeatureExtractor 接口<br/>+ HashingNgramFeatures]
        C[confidence.py<br/>ConfidenceProvider 接口<br/>+ confidence_score<br/>+ SyntheticConfidenceProvider]
        SY[synthetic.py<br/>合成数据 + 默认候选]
        TR[train.py<br/>SelfRefModel 置信头微调]
        RT[router.py<br/>route/route_local_or_cloud/route_batch]
        RG[routing.py<br/>sweep_thresholds/abstention_roc]
    end
    RT --> C
    RT --> M
    TR --> C
    TR --> F
    TR --> SY
    RG --> C
    C --> M
    SY --> M
```

- `models.py`：数据模型 `Endpoint`(22)、`Observation`(39)、`RouteDecision`(53)；tier 常量 `LOCAL_TIER/CLOUD_TIER`(13-14)、三态动作常量(16-18)。
- `features.py`：`FeatureExtractor` Protocol(15) 为本地模型编码器扩展点；`HashingNgramFeatures`(25) 是字符 n-gram 哈希替身（`extract` 44）。
- `confidence.py`：`CN_TOKEN/UN_TOKEN`(21-22)、`ConfidenceTerms`(26)、`ConfidenceProvider` Protocol(38) 为真实 token 概率注入点、`confidence_score`(49) 逐字实现 §3.2 公式、`SyntheticConfidenceProvider`(60) 是词法代理。
- `synthetic.py`：`make_default_candidates`(50)、`difficulty_of`(62)、`SyntheticExample`(71)、`make_synthetic_data`(80)。
- `train.py`：`SelfRefModel`(25) 置信头微调（`confidence` 70 / `score` 76 / `fit` 79，`fit` 内 answer 侧梯度 mask 见 132-137）。
- `router.py`：三态路由 `route`(56)、二态 `route_local_or_cloud`(40)、`route_batch`(93)、`_pick_endpoints`(26)。
- `routing.py`：`sweep_thresholds`(32，routing rate/accuracy)、`abstention_roc`(90，TPR/FPR)。

## 进程视图（运行时数据流 / 调用链）

```mermaid
sequenceDiagram
    participant C as caller
    participant RT as router.route
    participant CF as confidence_score
    participant P as ConfidenceProvider
    C->>RT: route(obs, candidates, provider, route_threshold, abstain_threshold)
    RT->>RT: _pick_endpoints (router.py:26)
    RT->>P: confidence(obs)
    P-->>RT: ConfidenceTerms(cn_logprob, un_logprob)
    RT->>CF: confidence_score(terms) (router.py:77)
    CF-->>RT: c ∈ (0,1)
    RT-->>C: RouteDecision(local|cloud|abstain)
```

- 前向路由：`route`(56) → `confidence_score`(77，即 `confidence.py:49` 的 log-space softmax 比值) → 三阈值分支 `c>=route_threshold → local`、`c>=abstain_threshold → cloud`、否则 `abstain`（`router.py:78-83`）。
- 训练：`SelfRefModel.fit`（`train.py:79-150`）全批量二元 softmax CE，`mask_incorrect=True` 时对不正确答案 mask **answer 侧**梯度（`train.py:135-137`）。
- `sweep_thresholds` 对每个阈值重放路由，`routing_rate = n_cloud/n`（`routing.py:60-71`）。
- 随机性全部注入（`random.Random(seed)`），确定性可复现。

## 开发视图（工程组织）

```mermaid
flowchart TB
    subgraph dir[implementations/self-ref]
        README[README.md]
        PY[pyproject.toml]
        PKG[self_ref/ 8 个模块]
        T[tests/ 4 个测试文件]
    end
    PKG --- README
    PKG --- PY
```

- 包结构 8 个模块（`__init__/models/features/confidence/synthetic/train/router/routing.py`），见 `README.md` 第七节目录树。
- **纯标准库**（`README.md:84` "无第三方依赖（仅标准库）"）。
- 测试组织：`tests/test_confidence.py`、`test_router.py`、`test_train.py`、`test_sweep.py`（共 21 用例）；`pyproject.toml` 声明 pytest 配置。
- 运行：`cd implementations/self-ref && python -m pytest`（21 passed，实测）。

## 物理视图（部署）

- **纯离线库，无真实部署节点**：`README.md` 明言「离线、纯 Python、可测试复现」；本地模型编码器与置信信号均为可注入接口（`features.py:15`、`confidence.py:38`）。
- 端/云映射由 `Endpoint` 承载：`model.py` 的 `Endpoint` 带 `tier`（`local`/`cloud`）与可选 `cost_per_token`/`seconds_per_step`（`models.py:34-35`）——后两者**仅报告，不参与路由决策**（`README.md` 第六节）。
- 论文「本地可微调小模型 + 云端 API + 拒答」由 `make_default_candidates`（`synthetic.py:50`）抽象为两个候选 endpoint；`_pick_endpoints`（`router.py:26`）要求恰好一个 local + 一个 cloud；拒答态 `endpoint=None`。

## 场景视图（端到端用例，串联前四视图）

```mermaid
flowchart LR
    A[make_synthetic_data<br/>synthetic.py:80] --> B[SelfRefModel.fit<br/>train.py:79]
    B --> C[confidence_score<br/>confidence.py:49]
    C --> D[route<br/>router.py:56]
    C --> E[sweep_thresholds<br/>routing.py:32]
    C --> F[abstention_roc<br/>routing.py:90]
```

主链路（`README.md` 第三节 demo）：

1. `make_synthetic_data(n, seed)`（`synthetic.py:80`）生成合成 query/自生成答案/`is_correct`。
2. `SelfRefModel(seed=0).fit(observations, labels)`（`train.py:79`）微调置信头（错误答案 answer 侧梯度 mask）。
3. 拟合后模型充当 `ConfidenceProvider`，`confidence_score` 得 `c`（`confidence.py:49`）。
4. `route(obs, candidates, model, route_threshold, abstain_threshold)` 输出 `local|cloud|abstain`（`router.py:56`）。
5. `sweep_thresholds` 得 routing rate 曲线 / `abstention_roc` 得 TPR-FPR（`routing.py:32` / `90`）。

复现性：固定 `seed` 复现同一置信分与路由决策（`README.md` 第五节；`tests/test_train.py:20`、`tests/test_sweep.py:57`）。