# RSI-Router 架构视图 + 设计视图（据架构方案 · arXiv 2609.34712）

> 本文档为 **B. 架构视图 + 设计视图**，依据 `plan.md`（论文），**不是据实现代码**。4+1 视图（据代码）见 `code-4plus1.md`。

## 第一部分 · 架构视图（系统级结构与抽象）

### 视图说明

描述 RSI-Router 作为「agentic 任务子任务级进化路由框架」的系统结构：离线演化（四阶段循环）与在线推理（小模型当路由器）两条链路，以及两模型 + proposal agent 的分工。受众 = 架构师 / 集成方。

### 系统上下文 / 角色与边界

```mermaid
flowchart LR
    TASK[用户任务] --> CTX[路由上下文<br/>query + 前3步历史 + 上次预测]
    CTX --> RT[小模型 S 当路由器<br/>Qwen3.5-9B]
    RT -->|预测子任务| STR[路由策略<br/>subtask -> L/S]
    STR -->|选模型 + 拼 skill| L[大模型 L<br/>DeepSeek-V4.1-Flash]
    STR -->|选模型 + 拼 skill| S[小模型 S<br/>Qwen3.5-9B]
    EVO[proposal agent Codex<br/>四阶段演化] -.驱动.-> STR
```

| 角色 | 位置 | 职责 |
|---|---|---|
| 大模型 L（DeepSeek-V4.1-Flash） | 云/边 | 承担强能力子任务；演化时也产大模型-only 基线轨迹 |
| 小模型 S（Qwen3.5-9B） | 端 | 承担可胜任子任务；**推理时当路由器**预测子任务 |
| proposal agent（Codex） | 离线 | 挖掘子任务、提议路由策略、诊断失败/冗余、生成 skill |
| 路由策略 / skill 库 | 离线产物 | subtask→model 映射 + `(子任务,模型)` skill |
| 轨迹 + 每任务反馈 | 训练集 | 演化信号来源 |

### 系统级分层与关键抽象

- **离线演化层** = proposal agent + 四阶段循环（G=6 轮，每轮 N=4 候选）+ 帕累托种群维护。
- **在线推理层** = 小模型路由器 + 路由策略 + skill 拼接。
- **关键抽象**：把「每一步选哪个模型」化为「**先预测子任务、再按子任务-模型映射指派**」，用**子任务**组织模型指派与经验复用；模型指派与执行 skill **互相依赖、必须联合演化**（§1/§2 三点观察）。

### 数据视角（数据是什么、从哪来、到哪去）

| 数据 | 来源 | 去向 | 时点 |
|---|---|---|---|
| 训练轨迹（trajectory） | 大/小模型-only 执行 | 四阶段演化（挖掘/诊断/比较） | 离线 |
| 子任务定义 + 识别规则 | Stage ① 挖掘 | 小模型路由器输入 | 离线→在线 |
| 路由策略（subtask→model） | Stage ② 提议 | 帕累托选择 + 推理指派 | 离线→在线 |
| 执行 skill | Stage ③ 诊断生成 | 共享 skill 库 → 推理拼接 | 离线→在线 |
| 验证集性能 + 成本 | 候选路由器评估 | 帕累托种群更新（Stage ④） | 离线 |
| 路由上下文（query+3 步历史） | 在线执行 | 小模型路由器预测 | 在线 |
| 每步响应 + 成本 | 被选模型 | 任务执行 / 成本核算 | 在线 |

### 关键设计决策与原因（引论文）

1. **子任务而非逐步独立决策**（§1）：*"organize the exploration of model assignments around reusable subtasks rather than treating every interaction step as an independent decision"*——复用 LLM 的任务先验，规避 RL 逐步探索的 credit assignment 难题。
2. **指派与 skill 联合演化**（§1）：*"model assignments and execution skills are interdependent and need to be improved jointly"*——skill 会改变小模型「能可靠做什么」，故二者不可孤立优化。
3. **被支配路由作负例**（§2.1）：archive `A` 保留被支配路由供后续轮改进，避免重复提议、提供经验。
4. **小模型当路由器**（§2）：推理时路由开销也交给小模型，符合「含路由调用 token」的成本口径。
5. **1:30 小模型成本参考比**（§3.1/附录 C）：GPU-hour 实测（总比 35.96）取近似 1:30 换算，非官方定价。

### 训练 / 更新视图

- **无梯度训练**；「更新」= 递归自改进演化（G=6 轮四阶段），由 proposal agent 驱动。
- 每轮：挖掘子任务 → 并行提议 N=4 策略 → skill 演化 → 帕累托选择；历史路由与 skill 跨轮复用。
- 验证集性能+成本指导更新，训练集轨迹/反馈指导具体挖掘与诊断（§3.1 disjoint splits）。

## 第二部分 · 设计视图（模块/组件级设计）

### 模块职责与接口

| 模块 | 职责 | 关键接口 |
|---|---|---|
| 子任务挖掘 | 轨迹 → 子任务定义 + 识别规则 | `mine(traces) → (subtasks, rules)` |
| 策略提议 | 子任务集 + 历史 → N=4 指派候选 | `propose(subtasks, history) → strategies` |
| skill 演化 | 候选轨迹 vs 大模型-only → `(子任务,模型)` skill | `evolve(candidates, traces) → skills` |
| 帕累托选择 | 历史+新路由（性能,成本）→ 前沿 + 负例 | `select(scores) → (front, negative)` |
| 子任务预测（路由器） | 上下文 + 定义/规则 → 子任务 | `predict(context) → subtask` |
| 推理路由 | 子任务 → 模型 → 拼 skill → 调用 | `route(context) → decision` |
| 成本核算 | 调用/token（含路由+skill）→ USD | `cost(model, tokens) → usd` |

### 依赖方向

`推理路由 → 路由策略 → (子任务挖掘 + 帕累托选择)`；`skill 演化 → 轨迹比较（候选 vs 大模型-only）`；`帕累托选择 ← 验证集性能+成本`。proposal agent 是演化层的驱动者；小模型路由器只消费离线产物（策略+skill）。

### 数据结构

- `SubtaskDefinition`：`name` + `description`。
- `IdentificationRule`：`subtask` + 识别文本规则（供预测）。
- `RoutingStrategy`：`subtask → {large, small}` 映射。
- `Skill`：`(subtask, model)` + 执行指引文本。
- `Trajectory`：多步 `(文本, 子任务标签, 各模型成败)`。
- `RouterDecision`：`subtask` + `model` + `skill_text`。

### 扩展点

- **路由器后端**：小模型（Qwen3.5-9B）可替换为任意 LLM 预测器（论文固定但可换）。
- **proposal agent**：Codex 可换其他大模型。
- **子任务/策略/skill 注入**：离线演化的产物可整体注入，推理结构不变。
- **成本单价**：1:30 参考比与官方价均可替换（接真实定价）。
