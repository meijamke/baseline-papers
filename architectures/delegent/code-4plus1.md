# Delegent 4+1 视图（据代码 · implementations/delegent）

> 本文档为 **C. Kruchten 4+1 视图**，**据实现代码**（`implementations/delegent/delegent_harness/` + 接入的官方 `delegent` 包），每个视图 = 视图说明 + Mermaid 图 + 代码依据（`file:line`）。架构方案/架构视图+设计视图见 `plan.md`/`views.md`。
> 本目录是「接入官方实现」：harness 逻辑 100% 委托官方包，本地只补契约层 + adapter + 离线 demo（见 `README.md` §一/§六）。

## 逻辑视图（组件/模块结构与职责）

```mermaid
flowchart LR
    subgraph pkg[delegent_harness]
        CT[contract.py<br/>DEFAULT_PRICES/cost/frontier_cost/slm_cost/normalize_usage/role/tier_for_role]
        AD[adapter.py<br/>get_delegent/answer/to_bench_result/assign_calls/summarize_ledger]
        OF[offline.py<br/>_ScriptedSLM/_ScriptedFrontier/run_demo]
    end
    subgraph official[官方 delegent 包（接入）]
        AG[agent.py answer]
        DL[delegate.py Delegate]
        RY[relay.py Relay.role]
        LD[ledger.py cost]
        BM[bm25.py build]
    end
    AD --> official
    OF --> AD
    CT -.逐行移植.-> LD
    CT -.逐行移植.-> RY
```

- `contract.py`：契约（逐行移植官方 `ledger.py`/`relay.py`）——`DEFAULT_PRICES`(30)、`ROLE_FRONTIER/SLM`(32-34)、`TIER_CLOUD/EDGE`(36-37)、`cost`(43)、`frontier_cost`(66)、`slm_cost`(72)、`normalize_usage`(87)、`role`(113)、`tier_for_role`(130)。
- `adapter.py`：官方薄封装——`is_available`(37)、`get_delegent`(42)、`answer`(53)、`to_bench_result`(66)、`assign_calls`(100)、`summarize_ledger`(109)。
- `offline.py`：离线 demo——`_ScriptedSLM`(36)、`_ScriptedFrontier`(56)、`make_corpus`(76)、`run_demo`(87)。
- 官方包（`adapter.py:20-34` 惰性 import）：`agent`/`bm25`/`corpus`/`delegate`/`frontier`/`ledger`/`relay`/`slm`/`sse`。

## 进程视图（运行时数据流 / 调用链）

```mermaid
sequenceDiagram
    participant O as offline.run_demo
    participant A as adapter.answer
    participant AG as 官方 agent.answer
    participant R as 官方 relay（按角色路由）
    participant F as frontier（scripted）
    participant S as SLM 子代理（scripted）
    O->>O: make_corpus -> bm25.build (76-84)
    O->>A: answer(question, frontier, corpus, delegate, ledger)
    A->>AG: delegent.agent.answer(...)
    AG->>R: 主循环调用 -> frontier；子代理调用 -> SLM
    R-->>F: frontier stream（第1轮委派 Delegate）
    F-->>R: tool_use Delegate
    R-->>S: SLM chat（search -> finish，含证据）
    S-->>AG: 报告 + evidence
    AG-->>O: raw result + ledger rows
    O->>A: to_bench_result(raw, prices, frontier_model)
    A-->>A: contract.frontier_cost (成本纯货币)
```

- 官方 `agent.answer`（`adapter.py:62`）跑 search 循环；relay 按模型名路由（主循环→frontier、子代理/辅助→SLM）。
- 成本：`to_bench_result`（`adapter.py:66`）→ `_usage_rows`(129) → `contract.frontier_cost`(66) → `cost`(`contract.py:43`)，按 `uncached×$2 + cached×$0.10 + output×$10` /1e6（`contract.py:61-62`）。
- 角色判定 `role`（`contract.py:113`）：`frontier if model == frontier_model else slm`（launcher 模式），`attached` 模式则只有命名 SLM 模型的调用归端（`contract.py:125-127`）。
- 延迟独立：`to_bench_result` 只透传 `seconds` 到 `wall_clock_seconds`（`adapter.py:92`），不进成本。

## 开发视图（工程组织）

```mermaid
flowchart TB
    subgraph dir[implementations/delegent]
        README[README.md]
        PY[pyproject.toml]
        CONFTEST[conftest.py]
        PKG[delegent_harness/ 4 个模块]
        T[tests/ 3 个测试文件]
    end
```

- 包结构 4 个模块（`__init__`/contract/adapter/offline），见 `README.md` 第 7 节。
- 依赖：契约级**仅标准库**（`README.md:59`）；完整 harness 需官方 `delegent`（pip 仅 `requests` + `numpy`）；`[official]`/`[test]` extras（`README.md:73-77`）。
- 测试组织：`tests/` 3 文件（test_contract 契约级、test_adapter/test_offline 官方对拍 `importorskip delegent`）。
- 运行：`python -m pytest -q`；demo 必须 `python -m delegent_harness.offline`（`README.md:97-98`，官方 `bm25.build` 用 multiprocessing）。

## 物理视图（部署）

- **接入官方实现**，不本地重写算法（`README.md:5-8`）。本地目录是「契约 + adapter + 离线 demo」；完整 harness、relay、Delegate、evidence check、BM25、frontier/SLM 后端全在官方 `delegent` 包。
- 直接可达官方路径：`relay.py::Relay.role`、`ledger.py::cost`、`agent.py::answer`、`delegate.py`、`bm25.py`（`README.md:45-53` 对应表）。
- 端/云映射由 `tier_for_role`（`contract.py:130`）给出：`frontier→cloud`、`slm→edge`。
- 真实端到端需 GPU + vLLM + API key，本环境未实测；已实测的是官方 CPU 单测（24 passed）+ `delegent index`/`delegent cost`/离线 search harness（`README.md §〇`）。

## 场景视图（端到端用例，串联前四视图）

```mermaid
flowchart LR
    A[make_corpus<br/>offline.py:76] --> B[run_demo<br/>offline.py:87]
    B --> C[官方 agent.answer<br/>委派->检索->报告->答案]
    C --> D[to_bench_result<br/>adapter.py:66]
    D --> E[bench 口径<br/>answer/quality_label/frontier_cost_usd/wall_clock_seconds]
```

主链路（`README.md` 第 3 节 demo + `offline.py::run_demo`）：

1. `make_corpus(tmp)` 自建两文档 BM25 语料 + 索引（`offline.py:76`，进程内 `d.bm25.build`）。
2. `run_demo` 组装 `_ScriptedFrontier`/`_ScriptedSLM` + `delegate.Delegate(slm, corpus)` + `ledger.Ledger()`（`offline.py:95-97`）。
3. `d.agent.answer(QUESTION, frontier, corpus, delegate, ledger=..., frontier_model=...)`（`offline.py:98`）——委派 1 个 subtask → SLM search/finish → frontier 最终答案 → ledger 记录 `[frontier, slm, frontier]`。
4. `to_bench_result(raw, prices={"gpt-x":(2.0,0.10,10.0)}, frontier_model="gpt-x")`（`offline.py:108`）得 `frontier_cost_usd`/`wall_clock_seconds`/`n_delegations`/`slm_calls`。
5. 质量标签离线不可判，`to_bench_result` 置 `quality_label=None` 待 bench 侧用隐藏测试/judge 回填（`adapter.py:83-84`）。