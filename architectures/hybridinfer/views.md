# HybridInfer 架构视图 + 设计视图（据架构方案 · arXiv 2609.30270）

> 本文档为 **B. 架构视图 + 设计视图**，依据 `plan.md`（论文），**不是据实现代码**。4+1 视图（据代码）见 `code-4plus1.md`。

## 第一部分 · 架构视图（系统级结构与抽象）

### 视图说明

描述「端边云三层热感知路由」的系统结构：请求观测（词数/多步/热裕量）→ 15 状态 → 已学 Q 表 → 贪心选 tier → 该 tier 推理；奖励由质量/延迟/成本/热惩罚 + locality bonus 构成。受众 = 架构师 / 集成方。

### 系统上下文 / 角色与边界

```mermaid
flowchart LR
    U[用户请求] --> R[热感知路由器<br/>状态+Q表+argmax]
    R -->|on-device| D[设备 Llama 3.2 3B q4<br/>MLC-LLM]
    R -->|edge| E[边缘 Llama 3.1 8B+检索<br/>Ollama]
    R -->|cloud| C[云端 GPT-4o]
    D --> OUT[响应]
    E --> OUT
    C --> OUT
    SIG[信号源 q/ℓ/c] -.进奖励.-> R
    TH[热裕量 headroom] -.观测.-> R
    TH -.热惩罚 p.-> R
```

| 角色 | 位置 | 职责 |
|---|---|---|
| 设备层 | 端（MLC-LLM） | Llama 3.2 3B q4 本地推理；本机产热、受热裕量约束 |
| 边缘层 | 边（Ollama） | Llama 3.1 8B + dense 检索；散热 |
| 云端 | 云（GPT-4o API） | 高质量/高延迟/有货币成本 |
| 路由器 | 编排层 | 观测→状态→argmax Q→tier |
| 信号源 | 注入 | 质量 BERTScore-F1 / 延迟 ms / 成本 USD/query |
| 热裕量监测 | 注入 | 5 档 headroom + 热惩罚模型 |

### 系统级分层与关键抽象

- **端/边/云三层**：能力、延迟、成本、产热特性各异；**关键抽象** = 把「选哪个 tier」化为**热感知的离线 Q 表**，让「设备何时值得留下本机算、何时该卸载」由奖励结构（尤其 b_local）决定。
- **locality bonus 是核心机制**：无 b_local 时最优策略退化为全 offload，说明热感知路由的「意义」本身依赖奖励里的 locality 项。

### 数据视角（数据是什么、从哪来、到哪去）

| 数据 | 来源 | 去向 | 时点 |
|---|---|---|---|
| 查询（word_count/multi_step） | 用户 | 状态（复杂度箱） | 在线 |
| 热裕量 headroom | 设备热传感器 | 状态（热裕量档）+ 热惩罚 | 在线 |
| 质量 q | 评测（BERTScore-F1 vs gold） | 奖励 w_q·q | 离线训练 |
| 延迟 ℓ / 成本 c | 实测（ms / USD） | 奖励 −w_l·ℓ −w_c·c | 离线训练 |
| 热惩罚 p | 热模型 | 奖励 −w_t·p | 离线训练 |
| 奖励 r | 四信号 + b_local | Q 更新 | 离线训练 |
| 转移 (s,a,r,s') | 部署轨迹（128 条） | 表格 Q-learning | 离线训练 |
| Q 表（15×3） | Q-learning 产物 | 贪心路由 | 推理 |
| tier 指派 | argmax Q | 对应层推理 | 在线 |

### 关键设计决策与原因（引论文）

1. **离线表格 Q-learning 而非在线**：128 条转移离线批量更新，无环境交互，可复现。
2. **状态 = 热裕量 × 复杂度（5×3=15）**：复杂度 `word_count + 20·multiStepFlag`（30/70 两阈值）用「多步」加权体现任务难度，与热裕量交叉成 15 状态。
3. **奖励五元式**：`w_q·q − w_l·ℓ − w_c·c − w_t·p + b_local·1[a=on-device]`，四信号权衡 + locality 项。
4. **b_local 作为热感知路由的必要条件**：论文核心洞见——无 b_local 时最优策略退化为全 offload。
5. **热惩罚只惩罚 on-device**：本机执行产热、卸载散热，故 p 只在 on-device 动作生效（热模型视角）。

### 训练 / 更新视图

- **离线批量 Q-learning**：对固定转移集整轮重复 `n_sweeps` 次，标准 Q 更新；超参（α/γ/sweeps）可注入。
- **权重未逐字给出**：`w_q/w_l/w_c/w_t/b_local` 与 c 的归一化公式论文未给，实现用文档化默认 + 参考值缩放（ℓ/c 拉到 0..1 量级）。

## 第二部分 · 设计视图（模块/组件级设计）

### 模块职责与接口

| 模块 | 职责 | 关键接口 |
|---|---|---|
| 状态空间 | 复杂度分箱 + 热裕量夹取 + 15 状态下标 | `complexity_bin(word_count, multi_step)` / `state_index(headroom, cbin)` |
| 信号源 | 给定 tier+复杂度箱返回 q/ℓ/c | `SignalsProvider.signals(tier, cbin) → TierSignals` |
| 热惩罚 | 给定 tier+热裕量档返回 p ∈ [0,1] | `ThermalPenaltyModel.penalty(tier, headroom_bin)` |
| 奖励 | 五元式逐项计算 | `compute_reward(signals, tier, headroom, thermal, cfg)` |
| Q-learning | 离线批量更新 + 贪心策略 | `learn_offline_q(transitions, params)` / `greedy_policy(q)` |
| 路由器 | 观测→状态→argmax Q→tier | `HybridInferRouter.route(obs) → RoutingDecision` |
| 合成转移 | 128 条 (s,a,r,s') | `make_synthetic_transitions(seed)` |

### 依赖方向

`观测 → 状态(state) → Q 表(qlearning) → 路由(router)`；奖励依赖「信号源 + 热惩罚 + 奖励配置」；Q 表依赖奖励（经合成转移）。**无反向依赖**：Q-learning 不依赖具体路由对象，信号/热惩罚/奖励配置均为可注入接口。

### 数据结构

- `Tier`：`ON_DEVICE | EDGE | CLOUD`（动作顺序固定，下标 0/1/2）。
- `Observation`：`word_count / multi_step / thermal_headroom`。
- `TierSignals`：`quality / latency_ms / cost_usd`。
- `Transition`：`(state, action, reward, next_state)`，state 为 0..14 下标。
- `QLearningParams`：`alpha=0.1 / gamma=0.9 / n_sweeps=200 / init_q=0.0`。
- `RoutingDecision`：`state / tier / signals / q_values(三档)`。

### 扩展点

- **信号源**：实现 `SignalsProvider` 接真实 BERTScore-F1/实测延迟/实测成本（替换 `DefaultSignals`）。
- **热惩罚**：实现 `ThermalPenaltyModel` 接真实热模型。
- **奖励权重**：`RewardConfig` 可注入（w_q/w_l/w_c/w_t/b_local + 归一化参考值）。
- **行为策略**：`make_synthetic_transitions(behavior=...)` 目前仅 `uniform`，可扩展其他行为策略。