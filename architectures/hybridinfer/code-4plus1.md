# HybridInfer 4+1 视图（据代码 · implementations/hybridinfer）

> 本文档为 **C. Kruchten 4+1 视图**，**据实现代码**（`implementations/hybridinfer/hybridinfer/`），每个视图 = 视图说明 + Mermaid 图 + 代码依据（`file:line`）。架构方案/架构视图+设计视图见 `plan.md`/`views.md`。
> 本目录是「论文复现（本地参考实现）」：官方仓库 `SimranKoul2026/HybridInfer` 404，据论文状态/奖励/过渡定义重实现，信号可注入、转移合成（`README.md:9-11`）。

## 逻辑视图（组件/模块结构与职责）

```mermaid
flowchart LR
    subgraph pkg[hybridinfer]
        MD[models.py<br/>Tier/TierSignals/Observation/Transition/QLearningParams/RoutingDecision]
        ST[state.py<br/>15 状态/复杂度分箱/state_index]
        SG[signals.py<br/>SignalsProvider/DefaultSignals/ThermalPenalty/RewardConfig/compute_reward]
        QL[qlearning.py<br/>zero_q/learn_offline_q/greedy_policy]
        RO[router.py<br/>HybridInferRouter]
        SY[synthetic.py<br/>make_synthetic_transitions]
        OF[offline.py<br/>run_demo]
    end
    MD --> ST
    ST --> RO
    MD --> SG --> QL
    SG --> SY --> QL
    QL --> RO
    SY --> OF --> RO
```

- `models.py`：契约——`Tier`(`models.py:13`)、`TIER_ORDER`(22)、`TierSignals`(35)、`Observation`(50)、`Transition`(64)、`QLearningParams`(74)、`RoutingDecision`(90)。
- `state.py`：15 状态——`N_STATES=15`(`state.py:16`)、`COMPLEXITY_THRESHOLDS=(30,70)`(19)、`MULTI_STEP_WEIGHT=20`(20)、`complexity_bin`(32)、`state_index`(47)。
- `signals.py`：奖励——`DefaultSignals`(`signals.py:36`)、`DefaultThermalPenalty`(79)、`RewardConfig`(90)、`compute_reward`(105)。
- `qlearning.py`：`zero_q`(15)、`learn_offline_q`(20)、`greedy_policy`(41)。
- `router.py`：`HybridInferRouter`(`router.py:18`，`route`(44)、`policy`(61))。
- `synthetic.py`：`N_TRANSITIONS=128`(33)、`make_synthetic_transitions`(36)。
- `offline.py`：`run_demo`(`offline.py:32`)。

## 进程视图（运行时数据流 / 调用链）

```mermaid
sequenceDiagram
    participant O as offline.run_demo
    participant SY as synthetic
    participant SG as signals.compute_reward
    participant QL as qlearning.learn_offline_q
    participant R as router.HybridInferRouter
    O->>SY: make_synthetic_transitions(seed=0)
    SY->>SG: compute_reward(sig, tier, headroom, thermal, cfg)
    SY-->>O: 128 条 (s,a,r,s')
    O->>QL: learn_offline_q(transitions)
    QL-->>O: 15×3 Q 表
    O->>R: HybridInferRouter(q)
    R-->>O: policy() 15 状态 tier
    O->>SY: make_synthetic_transitions(cfg b_local=0)
    O->>QL: learn_offline_q -> 消融 Q 表
    O-->>O: 对比 on-device 状态数（b_local 消融）
```

- 合成转移：`make_synthetic_transitions`(`synthetic.py:36`) 均匀采样 (headroom, complexity)，`compute_reward`(`signals.py:105`) 算 r，热漂移 on-device −1 / edge-cloud +1(`synthetic.py:70`)。
- Q-learning：`learn_offline_q`(`qlearning.py:20`) 整轮批量更新 `Q[s][a] += α(r + γ·max Q[s'][a'] − Q[s][a])`(`qlearning.py:36-37`)。
- 路由：`route`(`router.py:44`) → `_state`(`router.py:40`) → `argmax`(`router.py:47`) → `tier_from_index`。
- 消融：`offline.run_demo`(`offline.py:42-50`) 用 `replace(default_reward, b_local=0.0)` 重训并对比 on-device 状态数。

## 开发视图（工程组织）

```mermaid
flowchart TB
    subgraph dir[implementations/hybridinfer]
        README[README.md]
        PY[pyproject.toml]
        PKG[hybridinfer/ 7 个模块]
        T[tests/ 7 个测试文件]
    end
```

- 依赖**仅标准库**，Python ≥ 3.9 + pytest（README §四）。
- 测试：`tests/` 7 文件（models/state/signals/qlearning/synthetic/router/offline），README §四标注 `pytest -q` 46 个单测（离线确定性）。
- 运行：`python -m hybridinfer`（`__main__.py` → `offline.main`）。

## 物理视图（部署）

- **无真实三端部署**：端/边/云只是 `Tier` 枚举（`models.py:13-18`）＋ 注入信号，不接 MLC-LLM/Ollama/GPT-4o 真机（README §六）。
- 官方代码 `SimranKoul2026/HybridInfer` **404**，故本目录为论文重实现（README §一）。
- 端/边/云特性由 `DefaultSignals` 的数值体现：延迟 `6303/17991/28522 ms`(`signals.py:51-53`)、成本 `0.0053/0.0/0.0 USD`(`signals.py:55-57`) 引论文实测；质量是文档化占位（`signals.py:47-49`）。

## 场景视图（端到端用例，串联前四视图）

```mermaid
flowchart LR
    A[make_synthetic_transitions<br/>synthetic.py:36] --> B[learn_offline_q<br/>qlearning.py:20]
    B --> C[HybridInferRouter<br/>router.py:18]
    C --> D[route Observation<br/>router.py:44]
    D --> E[tier + signals<br/>models.py:90]
```

主链路（`offline.run_demo`，`offline.py:32`）：

1. `make_synthetic_transitions(seed=0)`（`offline.py:34`）生成 128 条转移。
2. `learn_offline_q`（`offline.py:35`）离线训练 15×3 Q 表。
3. `HybridInferRouter(q)`（`offline.py:36`）→ `policy()` 打印 15 状态 tier 表（`offline.py:39`）。
4. b_local 消融：`b_local=0` 重训 → on-device 状态数 0（全 offload）vs `b_local>0` → 3（`offline.py:42-50`）。
5. 样例路由：`route(Observation(...))`（`offline.py:52-66`）输出 tier + quality/latency/cost——策略结构与论文一致，Q 值/策略与论文 C7 数值不可比（README §六）。