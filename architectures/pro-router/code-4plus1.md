# Pro-Router 4+1 视图（据代码 · implementations/pro-router）

> 本文档为 **C. Kruchten 4+1 视图**，**据实现代码**（`implementations/pro-router/pro_router/`），每个视图 = 视图说明 + Mermaid 图 + 代码依据（`file:line`）。架构方案/架构视图+设计视图见 `plan.md`/`views.md`。
>
> ⚠️ **本目录是「接入官方实现」的薄封装，不是论文复现**：学得 verifier（67,329 参数 2 层 transformer）与 ship/escalate 路由决策 **100% 委托给官方 `prorouter` 包**（外部依赖，不在本仓库）；本仓库只补「契约层 + adapter + 离线 demo」。

## 逻辑视图（组件/模块结构与职责）

```mermaid
flowchart LR
    subgraph pkg[pro_router 本仓库]
        CON[contract.py<br/>四特征 + 阈值/校准契约<br/>逐行移植官方 features/calibrate]
        AD[adapter.py<br/>is_available/get_prorouter/route/to_bench_result]
        OFF[offline.py<br/>_DEMO/_fake_logprobs/run_demo]
        IN[__init__.py<br/>公共 API]
    end
    subgraph ext[官方 prorouter 包（外部依赖，不在本仓库）]
        OFFV[prorouter.Verifier<br/>67,329 参 2 层 transformer]
        OFFR[prorouter.Router.chat<br/>ship/escalate]
        OFFP[prorouter.features / calibrate]
    end
    OFF --> AD
    AD -->|get_prorouter| OFFV
    AD -->|get_prorouter| OFFR
    CON -.逐位对拍.-> OFFP
```

- `contract.py`：`N_FEATURES=4`(27)、`FEATURE_NAMES`(28)、`TOP_LOGPROBS=20`(29)、`from_token_logprobs`(36)、`from_openai`(66)、`as_features`(106)、`validate_features`(119)、`threshold_for_ship_rate`(133)、`threshold_for_accuracy`(140)、`threshold_for_loss`(161)、`auroc`(176)、`report`(196)。
- `adapter.py`：`is_available`(25)、`get_prorouter`(30 惰性 import + 安装指引)、`route`(42 委托官方 `Router`)、`to_bench_result`(68 映射到 bench 口径)。
- `offline.py`：`_DEMO`(21 8 问)、`_fake_logprobs`(35 合成 OpenAI 风格 log-probs)、`run_demo`(75)、`main`(92)。
- `__init__.py`：公共 API `route/to_bench_result/run_demo`（`__version__`(25)）。
- ⚠️ verifier 算法本体**不在本仓库**：`route` 里 `pr.Verifier.from_pretrained()`（`adapter.py:59-63`）与 `router.chat` 均来自官方包。

## 进程视图（运行时数据流 / 调用链）

```mermaid
sequenceDiagram
    participant U as 调用方
    participant AD as adapter.route
    participant R as 官方 Router.chat
    participant SM as 小模型后端(small)
    participant VF as 官方 Verifier
    participant LG as 大模型后端(large)
    U->>AD: route(messages, small, large)
    AD->>R: pr.Router(...).chat(messages)
    R->>SM: messages（返回 logprobs=True, top_logprobs=20）
    SM-->>R: OpenAI 响应含 logprobs
    R->>VF: features → score
    VF-->>R: p ∈ [0,1]
    alt p >= tau
        R-->>AD: tier="small"（ship）
    else p < tau
        R->>LG: messages（重答）
        LG-->>R: 大模型答案
        R-->>AD: tier="large"（escalate）
    end
    AD-->>U: to_bench_result(RouteResult)
```

- 特征契约路径（本仓库）：`from_openai`(66) → `from_token_logprobs`(36)，把 OpenAI log-probs 归一化成 `[T,4]`（chosen_logprob 透传、max_prob、负熵、position_frac）。
- 阈值契约：`threshold_for_ship_rate`(133) 分位数、`threshold_for_accuracy`(140) 精确率保底、`threshold_for_loss`(161) 错误占比上限、`auroc`(176) ROC 下面积。
- 离线 demo：`run_demo`(75) 用 stand-in 后端（`_demo_backends`(49)）→ 官方 `Router` → 8 问返回结果与 stats（官方 demo 复现 5 ship / 3 escalate）。
- 复现性：`test_adapter.py::test_features_match_official`(37) 与 `test_calibrate_match_official`(78) 在官方包存在时逐位对拍契约移植。

## 开发视图（工程组织）

```mermaid
flowchart TB
    subgraph dir[implementations/pro-router]
        README[README.md]
        PY[pyproject.toml]
        CONFTEST[conftest.py]
        PKG[pro_router/ 4 个模块]
        T[tests/ 3 个测试文件]
    end
```

- 包结构 4 个模块（`__init__`/`contract`/`adapter`/`offline`），见 `README.md` 第七节。
- 依赖：契约级仅 `numpy`（`pyproject.toml:12`）；完整路由需官方 `prorouter`（`pyproject.toml:17` 可选依赖 `[official]`）；train 需 torch、serving 需 Ray+vllm+GPU（README 第二节）。
- 测试组织：`tests/` 3 文件——`test_contract.py`（契约级，离线始终运行）、`test_adapter.py`（官方对拍，`importorskip`）、`test_offline.py`（demo 流程，`importorskip`），共 24 单测（契约级 15 个离线可跑）。

## 物理视图（部署）

- **本仓库 = 离线契约层，无真实模型/GPU/网络**：`offline.py` 用内置 stand-in 后端 + 合成 log-probs（`README.md` 第四节第 4 条），只展示路由流程。
- **真实路由 = 官方 `prorouter` 包**（需 `pip install`，见 `adapter.py:15-17` 与 README 第二节）：verifier 推理为纯 NumPy（无 GPU），serving 需 Ray+vllm==0.19.1+GPU（本环境未实测，README 第七节）。
- verifier 权重只训于 Qwen2.5-VL-7B（`prorouter/weights/qwen2.5-vl-7b.npz`），**换小模型不可迁移**（README 第四节第 2 条）。
- 成本轴缺位：路由决策本身不计算成本/延迟（`adapter.py:74-75` docstring），`to_bench_result` 透传 `small_latency_s/large_latency_s` 供 bench 侧补延迟/成本（README 第五节）。

## 场景视图（端到端用例，串联前四视图）

```mermaid
flowchart LR
    A[pip install 官方 prorouter<br/>README 第二节] --> B[run_demo<br/>offline.py:75]
    B --> C[官方 Router.chat × 8<br/>stand-in 后端]
    C --> D[RouteResult<br/>tier/score/threshold]
    C --> E[stats: 5 ship / 3 escalate]
```

主链路（`README.md` 第三节 demo）：

1. `pip install "prorouter @ git+..."` 安装官方实现（仅 NumPy）。
2. `run_demo()`（`offline.py:75`）用 stand-in 后端 + 官方 verifier 路由 8 问。
3. 每问返回 `RouteResult`（`tier/score/threshold/…`），官方 demo 复现 **5 ship / 3 escalate**、ship rate 62%（`test_adapter.py:109-119`）。
4. 真实端点：`route(messages, small=Endpoint(...), large=Endpoint(...))`（`adapter.py:42`），小模型返回 `logprobs=True, top_logprobs=20`。
5. 复现性：契约移植在官方包存在时逐位对拍（`tests/test_adapter.py`），demo 统计与官方一致。