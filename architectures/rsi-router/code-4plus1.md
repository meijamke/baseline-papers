# RSI-Router 4+1 视图（据代码 · implementations/rsi-router）

> 本文档为 **C. Kruchten 4+1 视图**，**据实现代码**（`implementations/rsi-router/rsi_router/`），每个视图 = 视图说明 + Mermaid 图 + 代码依据（`file:line`）。架构方案/架构视图+设计视图见 `plan.md`/`views.md`。

## 逻辑视图（组件/模块结构与职责）

```mermaid
flowchart LR
    subgraph pkg[rsi_router]
        MO[models.py<br/>Endpoint/SubtaskDefinition/IdentificationRule/Skill/RoutingStrategy/RouterKnowledge/TraceStep/RouterDecision]
        SY[synthetic.py<br/>CATALOG/make_synthetic_traces/default_knowledge/make_default_endpoints]
        MI[mining.py<br/>SubtaskMiner/RuleBasedSubtaskMiner]
        EV[evolution.py<br/>generate_routing_candidates/evolve_skills/pareto_select/evolve_router]
        CO[cost.py<br/>Pricing/route_cost_usd]
        RT[router.py<br/>SubtaskPredictor/RuleBasedSubtaskPredictor/route]
        OF[offline.py<br/>run_demo]
    end
    EV --> MI
    EV --> CO
    EV --> SY
    RT --> MO
    OF --> EV
    OF --> RT
```

- `models.py`：可注入契约——`LARGE_MODEL_ID`/`SMALL_MODEL_ID`(19-20)、`HISTORY_STEPS=3`(28)、`Endpoint`(46)、`SubtaskDefinition`(55)、`IdentificationRule`(63)、`Skill`(78)、`RoutingStrategy`(92)、`RouterKnowledge`(104)、`TraceStep`(122)、`RouterDecision`(149)。
- `synthetic.py`：合成降级——`CATALOG`(38)、`LARGE_COMPETENCE`(73)、`SKILL_BOOST`(74)、`make_synthetic_traces`(118)、`make_synthetic_datasets`(133)、`default_knowledge`(146)、`make_default_endpoints`(165)。
- `mining.py`：Stage ①——`SubtaskMiner`(18)、`RuleBasedSubtaskMiner`(27)、`_discriminative`(65)。
- `evolution.py`：Stage ②③④——`N_CANDIDATES=4`(40)、`N_ROUNDS=6`(42)、`generate_routing_candidates`(76)、`evolve_skills`(116)、`pareto_select`(189)、`evolve_router`(234)。
- `cost.py`：`Pricing`(35)、`route_cost_usd`(62)。
- `router.py`：`SubtaskPredictor`(25)、`RuleBasedSubtaskPredictor`(34)、`route`(55)。
- `offline.py`：`run_demo`(13)。

## 进程视图（运行时数据流 / 调用链）

```mermaid
sequenceDiagram
    participant O as offline.run_demo
    participant E as evolution.evolve_router
    participant M as mining.RuleBasedSubtaskMiner
    participant S as evolution.evolve_skills
    participant P as evolution.pareto_select
    participant R as router.route
    O->>E: evolve_router(mining, validation, g=6, n=4, seed)
    E->>M: miner.mine(mining_traces) -> (defs, rules)
    E->>S: evolve_skills(mining_traces) -> skills
    loop G=6 轮
        E->>E: generate_routing_candidates(subtasks, small_est, rng)
        E->>P: pareto_select(population + new_scores)
    end
    E-->>O: EvolutionResult(knowledge)
    O->>R: route(history, knowledge, predictor, endpoints)
    R-->>O: RouterDecision(subtask/model/endpoint/skill/confidence)
```

- `evolve_router`（`evolution.py:234`）：先 `miner.mine`(249) 得子任务定义+规则，再 `evolve_skills`(252) 确定性生成 skill（跨轮复用），随后 `for generation in range(g)`(259) 每轮 `generate_routing_candidates`(260) + `score_strategy`(276) + `pareto_select`(279) 更新种群，负例入 `avoid`(282-286)。
- Stage ② 候选（`evolution.py:76`）：全大/全小/贪心 + 贪心扰动（种子 RNG），避开负例 `avoid`。
- Stage ③ skill（`evolution.py:116`）：大模型失败→大模型 skill；小模型本就能成功（冗余）→小模型 skill，`boost=SKILL_BOOST`(0.05)。
- Stage ④ 帕累托（`evolution.py:189`）：`dominates`(58) 判支配，返回（前沿, 负例）。
- 推理 `route`（`router.py:55`）：`predictor.predict`(67) → `strategy.model_for(subtask)`(68) → `skill_for(subtask, model)`(69) → 取 endpoint 拼 `RouterDecision`。预测器取**最近 3 步**历史（`router.py:40` `history[-HISTORY_STEPS:]`）。
- 成本 `route_cost_usd`（`cost.py:62`）：执行调用（含 skill 上下文 token）+ 小模型路由调用，均按 `Pricing`（小模型 = 大模型 × `SMALL_RATIO=1/30`，`cost.py:29`）。

## 开发视图（工程组织）

```mermaid
flowchart TB
    subgraph dir[implementations/rsi-router]
        README[README.md]
        PY[pyproject.toml]
        PKG[rsi_router/ 8 个模块]
        T[tests/ 7 个测试文件]
    end
```

- 包结构 8 个模块（models/synthetic/mining/evolution/cost/router/offline/`__init__`/`__main__`），见 `README.md` 第 7 节。
- 依赖：**仅标准库**（`README.md:84`），测试用 pytest。
- 测试组织：`tests/` 7 文件（test_models/test_synthetic/test_mining/test_cost/test_evolution/test_router/test_offline），共 44 passed（README 实测声明）。
- 运行：`cd implementations/rsi-router && python -m pytest -q`；demo `python -m rsi_router`。

## 物理视图（部署）

- **纯离线标准库实现，无真实 LLM/GPU/网络**：`README.md` 明言「离线可跑、无 GPU/网络/真实 LLM」。
- 两个 endpoint 由 `make_default_endpoints()`（`synthetic.py:165`）抽象为 `cloud`（大模型）/`on-device`（小模型），对应论文大模型≈云/边、小模型≈端。
- 演化驱动（Codex proposal agent）离线不可得 → 用规则/启发式 + 合成数据替代（`README.md` 第 6 节 fidelity 表逐项对照）：`RuleBasedSubtaskMiner`、`generate_routing_candidates`、`evolve_skills`、`RuleBasedSubtaskPredictor` 均为确定性替代。
- 成本单价为**文档化占位价**（`cost.py:25-26`，$1.00/$2.00 per 1M token），1:30 小模型比与「含路由+skill 上下文」逐字保留；接真实官方价只需替换 `Pricing`。

## 场景视图（端到端用例，串联前四视图）

```mermaid
flowchart LR
    A[make_synthetic_datasets<br/>synthetic.py:133] --> B[evolve_router<br/>evolution.py:234]
    B --> C[EvolutionResult.knowledge<br/>subtasks/rules/strategy/skills]
    C --> D[route<br/>router.py:55]
    D --> E[RouterDecision<br/>subtask/model/endpoint/skill]
```

主链路（`README.md` 第 2 节 demo + `offline.py::run_demo`）：

1. `make_synthetic_datasets(seed=0)` 得挖掘集 + 验证集（`synthetic.py:133`，不同种子段无共享步骤）。
2. `evolve_router(mining, validation, g=6, n=4, seed=0)` 四阶段演化（`evolution.py:234`）。
3. 从结果取 `knowledge`（子任务/规则/策略/skill），用 `RuleBasedSubtaskPredictor()` + `make_default_endpoints()` 组装推理。
4. `route(history, knowledge, predictor, endpoints)` 输出 `subtask/model/endpoint/skill_text/confidence`（`router.py:55`）。
5. 复现性：随机性全来自显式种子（`make_synthetic_traces(seed)`、`evolve_router(seed)`），固定 seed 完全可复现（`tests/test_synthetic.py` / `test_offline.py` 覆盖）。
