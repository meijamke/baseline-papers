# Hera 4+1 视图（据代码 · implementations/hera）

> 本文档为 **C. Kruchten 4+1 视图**，**据实现代码**（`implementations/hera/hera/`），每个视图 = 视图说明 + Mermaid 图 + 代码依据（`file:line`）。架构方案/架构视图+设计视图见 `plan.md`/`views.md`。

## 逻辑视图（组件/模块结构与职责）

```mermaid
flowchart LR
    subgraph pkg[hera]
        TY[types.py<br/>Endpoint/Observation/Trajectory]
        CFG[config.py<br/>HeraConfig]
        NN[nn.py<br/>Linear/LayerNorm/CausalSelfAttention/FFN/TransformerBlock]
        MD[model.py<br/>HeraModel 二分类头]
        EN[encode.py<br/>StateEncoder + DefaultStateEncoder]
        RT[router.py<br/>HeraRouter]
        ENV[environment.py<br/>SyntheticEnvironment]
        IL[il.py<br/>select_x_diff/consistency_label/build_il_dataset]
        RL[rl.py<br/>rollout/group_states/preference_label/derive_labels]
        TR[train.py<br/>train_classifier/train_hera]
    end
    RT --> MD
    MD --> NN
    RT --> EN
    IL --> ENV
    RL --> ENV
    TR --> RT
```

- `nn.py`：手写反向的 Transformer 组件——`Linear`(29)、`LayerNorm`(72)、`CausalSelfAttention`(121)、`FFN`(198)、`TransformerBlock`(228)。
- `model.py`：`HeraModel`(21)（embedding → 因果自注意力+FFN → 二分类头）；`proba_cloud`(131)、`decision`(134)。
- `encode.py`：`StateEncoder` Protocol(18)、`DefaultStateEncoder`(43)。
- `il.py`：`select_x_diff`(24)、`consistency_label`(42)、`build_il_dataset`(49)、`bce_loss_grad`(63)。
- `rl.py`：`rollout_decisions`(25)、`group_states`(91)、`preference_label`(107)、`derive_labels`(132)、`build_rl_dataset`(150)。
- `router.py`：`HeraRouter`(22)（`logit`33/`proba_cloud`36/`decide`39/`sample`43/`select`50/`rank`62）。
- `train.py`：`train_classifier`(30)、`evaluate_policy`(68)、`train_hera`(103)。

## 进程视图（运行时数据流 / 调用链）

```mermaid
sequenceDiagram
    participant T as train_hera
    participant IL as il.build_il_dataset
    participant ENV as SyntheticEnvironment
    participant MD as HeraModel
    participant RL as rl.build_rl_dataset
    T->>ENV: oracle_cloud/device_trajectory
    T->>IL: build_il_dataset(tasks, env, delta)
    IL-->>T: D_IL
    T->>MD: train_classifier(D_IL)  (BCE)
    T->>RL: rollout_trajectories + build_rl_dataset
    RL-->>T: D_RL
    T->>MD: train_classifier(D_RL, beta*||phi-phi_IL||^2)
```

- IL 阶段：`select_x_diff`（`il.py:24`）→ `consistency_label`（`il.py:42`）→ `build_il_dataset`（`il.py:49`）→ BCE 训练（`train.py:30`）。
- RL 阶段：温度缩放 `rollout_decisions`（`rl.py:25`）→ `state_key` 分桶（`rl.py:62`）→ `group_states`（`rl.py:91`）→ `derive_labels`（`rl.py:132`）→ BCE+IL 正则。
- 偏好规则 `preference_label`（`rl.py:107`）实现 Eq.10 三支路；完全平局保守选设备省云（`rl.py:129`）。
- 前向路由：`HeraRouter.select`（`router.py:50`）按二值决策选同 tier 端点。

## 开发视图（工程组织）

```mermaid
flowchart TB
    subgraph dir[implementations/hera]
        README[README.md]
        PY[pyproject.toml]
        DEMO[demo.py]
        PKG[hera/ 12 个模块]
        T[tests/ 8 个测试文件]
    end
```

- 包结构 12 个模块（config/types/encode/nn/model/router/environment/il/rl/train/__init__），见 `README.md` 第六节目录树。
- 依赖：**仅 numpy**（`README.md:69`），无网络/真机/GPU/付费 API。
- 测试组织：`tests/` 8 文件（conftest/test_environment/test_il/test_model/test_preference/test_rl/test_router/test_seed）；**须在 `implementations/hera/` 目录内运行**（`README.md:70` `cd implementations/hera && python -m pytest`），共 40 passed（实测）。
- `demo.py`：合成环境 → 两阶段训练 → select 接口演示。

## 物理视图（部署）

- **纯离线 numpy 库，无真实端/云节点**：`README.md` 明言「离线可跑，不依赖网络/真机/付费 API」。
- 端/云抽象由 `Endpoint`（`types.py:19`）承载：`tier ∈ {"device","cloud"}` + `cost_per_call`/`latency_s`（`types.py` 字段，仅报告不进目标）。
- 论文「协调器与设备模型同侧、云走 API」的部署形态在代码里对应「协调器是本地模型 + cloud 端点」，但 `DefaultStateEncoder`（`encode.py:43`）是确定性哈希回退，**不接真机 hidden states**（见 `README.md` 第五节 fidelity 表）。

## 场景视图（端到端用例，串联前四视图）

```mermaid
flowchart LR
    A[SyntheticEnvironment<br/>environment.py:37] --> B[build_il_dataset<br/>il.py:49]
    B --> C[train_classifier IL<br/>train.py:30]
    C --> D[rollout + build_rl_dataset<br/>rl.py:44/150]
    D --> E[train_classifier RL<br/>train.py:30]
    E --> F[HeraRouter.select<br/>router.py:50]
```

主链路（`README.md` 第四节 demo / `demo.py`）：

1. `SyntheticEnvironment`（`environment.py:37`）生成难度序列任务；设备仅能正确完成 `difficulty ≤ device_capacity` 的步，云恒正确。
2. IL 冷启动（`il.py:49`）→ 二分类训练（`train.py:30`）。
3. 温度采样 rollout（`rl.py:44`）→ 状态分组 → ε 偏好（`rl.py:150`）→ BCE+IL 正则更新。
4. `HeraRouter.select(obs, endpoints)`（`router.py:50`）输出每步选中 endpoint。
5. 复现性：固定 `seed` 复现同一轨迹决策（`tests/test_seed.py`）。
