# Hera 架构视图 + 设计视图（据架构方案 · arXiv 2605.24598）

> 本文档为 **B. 架构视图 + 设计视图**，依据 `plan.md`（论文），**不是据实现代码**。
> 4+1 视图（据代码）见 `code-4plus1.md`。

## 第一部分 · 架构视图（系统级结构与抽象）

### 视图说明

描述 Hera 作为「step 级设备-云协调」系统的静态结构、端/云分工、数据来源与流向、训练/更新闭环。受众 = 架构师 / 集成方。

### 系统上下文 / 角色与边界

```mermaid
flowchart LR
    ENV[长程 agent 环境<br/>ALFWorld/WebShop/AppWorld] -->|状态 s_t| DEV[设备 agent<br/>Qwen2.5-7B]
    DEV -->|状态 (s_t,x)| H[Hera 协调器<br/>500M + 二分类头]
    H -->|r_φ=0| DEV
    H -->|r_φ=1| CLD[云端 agent<br/>Qwen-Max]
    DEV -->|动作 a_t| ENV
    CLD -->|动作 a_t| ENV
```

| 角色 | 位置 | 职责 |
|---|---|---|
| 设备 agent（Qwen2.5-7B-Instruct） | device（RTX 4090 / MNN） | 执行常规步骤；低延迟、低成功率 |
| 云端 agent（Qwen-Max API） | cloud | 执行难步骤；高成功率、高成本 |
| Hera 协调器 | device 端（与设备模型同侧） | 每步二值决定「设备 / 云」；本身轻量（+61ms/step） |
| 环境 | 外部 | 提供状态、执行动作、返回回报 |

### 系统级分层与关键抽象

- **端层** = 设备 agent + Hera 协调器（协调器与设备模型同部署，§6.4 "deploying Hera on device"）。
- **云层** = 云端 agent（API）。
- **关键抽象**：把「每步是否值得叫云」化为一个 **Bernoulli 二分类**（`p_φ = σ(ℓ_φ)`）；「同一状态」分组是 RL 监督信号的生成单元（§5.2 state grouping）。
- **拓扑**：单设备-单云二值；无独立 edge 层（§6.2 假设同步/低延迟/常连接）。

### 数据视角（数据是什么、从哪来、到哪去）

| 数据 | 来源 | 去向 | 时点 |
|---|---|---|---|
| 任务指令 `x`、步状态 `s_t` | 环境 / 设备模型编码 | 协调器输入 | 在线 |
| 设备轨迹 `τ_d`、云轨迹 `τ_c` | rollout 两策略 | 回报差 → `X_diff` | 离线（IL） |
| IL 标签 `y_t=1−𝕀[a^e=a^c]` | 云轨迹在设备重放 | BCE 训练 | 离线（IL） |
| 回报 `R(τ)`、未来云调用 `C_{i,t}` | rollout | 决策条件估计 `R̂/Ĉ` | 离线（RL） |
| 偏好标签 `y(s)` | Eq.10 规则 | BCE+IL 正则更新 | 离线（RL） |
| 路由决策 `r_φ` | 协调器 | 端/云分派 | 在线 |

### 关键设计决策与原因（引论文）

1. **step 级而非 task 级路由**（§4）：*"34.9% (39.3%) of steps produce identical outputs"*——大部分步骤设备能追平云，只有少数难步需云。
2. **IL 冷启动**（§5.1）：用「动作一致性」监督，把路由变成可监督分类，提供强先验。
3. **RL 用诱导的分类目标而非策略梯度**（§5.2 脚注 1）：直接联合优化成功 + 云成本，且训练稳定。
4. **ε 平局偏好**（Eq.10）：回报相当则选云调用更少者，显式控 success vs cloud-cost。
5. **协调器轻量**（§6.4）：仅 +61ms/step，换来 46.3% 云调用率下 92.5% 的 cloud-only 成功率。

### 训练 / 更新视图

- **两阶段离线训练**：IL（BCE 冷启动）→ RL（ε 偏好标签 + BCE + IL 正则）。
- **无在线更新机制**：论文未描述线上增量学习；ε 是部署时的 trade-off 旋钮。
- 微基准（§6.4）：协调器与设备模型同机部署（RTX 4090，MNN 引擎）。

## 第二部分 · 设计视图（模块/组件级设计）

### 模块职责与接口

| 模块 | 职责 | 关键接口 |
|---|---|---|
| 协调器本体（Transformer + 二分类头） | `(s_t,x) → logit → p_φ` | `forward(s,x) → ℓ`；`proba_cloud → p`；`decide → {0,1}` |
| 状态编码 | 轨迹历史/状态 → 稠密表示 | `encode(obs) → h` |
| IL 阶段 | 选 `X_diff`、造一致性标签、BCE | `select_x_diff`；`consistency_label`；`build_il_dataset` |
| RL 阶段 | 温度采样 rollout、状态分组、ε 偏好、BCE+正则 | `rollout`；`group_states`；`preference_label`；`derive_labels` |
| 环境/rollout | 执行动作、返回回报与未来云调用 | `run_trajectory` |

### 依赖方向

`协调器本体 ← 状态编码 ← 观测`；`IL 阶段 → 协调器权重`；`RL 阶段 → 协调器权重（以 IL 权重为正则锚点）`。环境只被 IL/RL 阶段消费，不依赖协调器。

### 数据结构

- `Observation`：当前观测特征 + 文本 + 轨迹历史（可注入）。
- `Trajectory`：步记录序列（每步含决策、回报、`remaining_cloud`）。
- `StateGroup`：同一状态的分组访问 `{decision: [(return, remaining_cloud), ...]}`。
- `Endpoint`：`tier ∈ {device, cloud}` + `cost_per_call`/`latency_s`（仅报告）。

### 扩展点

- `StateEncoder`：接真机 hidden states / logprobs 的点（论文输入即大模型轨迹编码）。
- 环境：真实 ALFWorld/WebShop/AppWorld 替换合成环境。
- `ε` / `β` / `γ`：trade-off 与探索/正则超参。
