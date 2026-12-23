# Structure-Aware-Uncertainty 4+1 视图（据代码 · implementations/structure-aware-uncertainty）

> 本文档为 **C. Kruchten 4+1 视图**，**据实现代码**（`implementations/structure-aware-uncertainty/structure_aware_uncertainty/`），每个视图 = 视图说明 + Mermaid 图 + 代码依据（`file:line`）。架构方案/架构视图+设计视图见 `plan.md`/`views.md`。
> 本目录是「未能接入官方复现包（4open.science 需登录）→ 本地参考实现」：算法按论文逐式重实现，输入（token 熵）与训练数据用可注入接口 + 合成数据显式降级（见 `README.md` §〇/§七）。

## 逻辑视图（组件/模块结构与职责）

```mermaid
flowchart LR
    subgraph pkg[structure_aware_uncertainty]
        UT[util.py<br/>quantile/mean/pstdev/top-k]
        TX[taxonomy.py<br/>STATEMENT_TYPES/depth_bin/statement_type_of]
        EN[entropy.py<br/>shannon_entropy/align_tokens_to_lines]
        ST[structure.py<br/>LineRecord/line_infos/analyze]
        FE[features.py<br/>29 features/CellStats/compute]
        PR[predict.py<br/>LogisticRisk/RandomForestRisk/CombinedRisk/roc_auc]
        AL[align.py<br/>Alignment/build_alignment/select_threshold]
        RO[router.py<br/>RoutingPolicy/build_routing_policy]
        SY[synthetic.py<br/>ScoredProgram/make_function_programs/...]
        OF[offline.py<br/>run_demo]
    end
    EN --> ST --> FE --> PR
    FE --> AL --> RO
    PR --> RO
    SY --> OF --> RO
    TX --> ST
    UT --> ST
```

- `entropy.py`：式(1) 逐字——`shannon_entropy`(`entropy.py:15`)、`TokenEntropy`(36)、`align_tokens_to_lines`(43)。
- `structure.py`：式(2)(3)——`LineRecord`(`structure.py:30`)、`line_infos`(125)、`_line_metrics`(174)、`analyze`(186)、`all_tokens`(228)。
- `taxonomy.py`：Table I——`STATEMENT_TYPES`(`taxonomy.py:18`)、`MAX_DEPTH_BIN=4`(34)、`depth_bin`(37)、`statement_type_of`(51)。
- `features.py`：29 特征——`global_features`(`features.py:36`)、`CellStats`(55)、`build_cell_stats`(77)、`cell_features`(107)、`axis_features`(129)、`FEATURE_NAMES`(158)、`compute`(177)。
- `predict.py`：预测器——`RiskPredictor`(`predict.py:31`)、`LogisticRisk.fit`(69)、`RandomForestRisk.fit`(140)、`CombinedRisk`(259)、`roc_auc`(286)。
- `align.py`：RQ4 对齐——`ecdf`(33)、`Alignment.align`(48)、`build_alignment`(59)、`select_threshold`(67)。
- `router.py`：端/云指派——`RouteDecision`(22)、`RoutingPolicy.route`(41)、`cloud_call_share`(54)、`build_routing_policy`(61)。

## 进程视图（运行时数据流 / 调用链）

```mermaid
sequenceDiagram
    participant O as offline.run_demo
    participant SY as synthetic
    participant ST as structure.analyze
    participant FE as features
    participant PR as predict.CombinedRisk
    participant AL as align + router
    O->>SY: make_function_programs (seed=0)
    O->>ST: analyze -> LineRecord (逐程序)
    O->>FE: build_cell_stats + compute (29 特征)
    O->>PR: CombinedRisk.fit(train_X, train_y)
    O->>SY: make_agent_patches (无标签, seed=1000+seed)
    O->>AL: build_routing_policy(predictor, train_X, agent_raw_X, fraction)
    AL->>AL: 分位数对齐 + select_threshold(fraction)
    O->>SY: make_eval_patches (有标签, seed=2000+seed)
    O->>AL: policy.route_all(eval_X) -> RouteDecision[]
    O-->>O: 汇总 cloud_share / precision / recall / token_share
```

- 训练：`run_demo` 先建函数级程序 → `analyze`(`structure.py:186`) → `build_cell_stats`(`features.py:77`) → `compute`(`features.py:177`) → `CombinedRisk().fit`(`predict.py:268`)，留出集算 `roc_auc`(`offline.py:56-60`)。
- 对齐+阈值：`build_routing_policy`(`router.py:61`) → `build_alignment`(`align.py:59`) + `select_threshold`(`align.py:67`，取 `(1−fraction)` 风险分位)。
- 路由：`RoutingPolicy.route`(`router.py:41`) → `alignment.align` → `predictor.predict_risk` → `risk > threshold → cloud`(44)。

## 开发视图（工程组织）

```mermaid
flowchart TB
    subgraph dir[implementations/structure-aware-uncertainty]
        README[README.md]
        PY[pyproject.toml]
        PKG[structure_aware_uncertainty/ 10 个模块]
        T[tests/ 8 个测试文件]
    end
```

- 依赖**仅标准库**（`ast`/`tokenize`/`math`/`random`/`bisect`），Python ≥ 3.10 可跑全量 demo（README §五）。
- 测试：`tests/` 8 文件（test_entropy/taxonomy/structure/features/predict/align/router/synthetic），README §五标注 `pytest -q` 42 个单测（离线确定性）。
- 运行：`python -m structure_aware_uncertainty`（`__main__.py` → `offline.main`）。

## 物理视图（部署）

- **无真实 LLM / 云端 / GPU 接入**：端/云只是 `LOCAL="local"`/`CLOUD="cloud"`(`router.py:18-19`) 输出标记，不接真机、不付费 API（README §七）。
- 原复现包（匿名 4open.science）**未能接入**（需登录/评审 token，README §〇），故算法按论文逐式本地重实现。
- token 熵来自调用方注入（`ScoredProgram.line_entropies`，`synthetic.py:47`），接真实模型只需在解码侧取 logprobs 传入。
- 端/云映射由 `RoutingPolicy.local_name/cloud_name`(`router.py:38-39`) 给出，默认 `local`/`cloud`。

## 场景视图（端到端用例，串联前四视图）

```mermaid
flowchart LR
    A[make_function_programs<br/>synthetic.py:277] --> B[analyze+compute<br/>offline.py:52-53]
    B --> C[CombinedRisk.fit<br/>predict.py:268]
    C --> D[make_agent_patches<br/>synthetic.py:285]
    D --> E[build_routing_policy<br/>router.py:61]
    E --> F[route_all eval<br/>offline.py:72]
    F --> G[cloud_call_share/token_share<br/>router.py:54 / offline.py:82]
```

主链路（`offline.run_demo`，`offline.py:45`）：

1. `make_function_programs(seed=0)` 建带标签函数级程序（`synthetic.py:277`）。
2. 拟合 cell CDF 与 29 特征（`offline.py:52-53`），`CombinedRisk().fit`（`offline.py:56`）＋ 留出 AUC。
3. `make_agent_patches` 无标签 patch（`offline.py:63`）→ `build_routing_policy(..., fraction=0.25)`（`offline.py:71`）做无监督对齐＋阈值。
4. `make_eval_patches` 有标签 patch（`offline.py:67`）→ `policy.route_all`（`offline.py:72`）。
5. 汇总 cloud-call share（`router.py:54`）、routing precision/recall、token share、三种阈值（`offline.py:76-91`）——与论文数值不可比，仅验证管线结构与路由语义（README §七）。