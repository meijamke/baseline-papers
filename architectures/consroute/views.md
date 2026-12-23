# ConsRoute 架构视图 + 设计视图（据架构方案 · arXiv 2603.21237）

> 本文档为 **B. 架构视图 + 设计视图**，依据 `plan.md`（论文），**不是据实现代码**。4+1 视图（据代码）见 `code-4plus1.md`。

## 第一部分 · 架构视图（系统级结构与抽象）

### 视图说明

描述 ConsRoute 作为「端边云三层一致性感知路由」系统的静态结构、三层分工、数据来源与流向、离线监督/在线路由/在线阈值适应三条链路。受众 = 架构师 / 集成方。

### 系统上下文 / 角色与边界

```mermaid
flowchart LR
    Q[用户 query] --> REP[提示引导表示<br/>DLM prefill 末 token h_T]
    REP --> MLP[轻量 MLP f_theta<br/>预测一致性 S_hat(x)]
    MLP --> TH[簇阈值 tau1,tau2<br/>K-means + 贝叶斯优化]
    TH -->|S_hat>=tau2| DLM[设备 DLM Qwen3-1.7B]
    TH -->|tau1<=S_hat<tau2| ELM[边缘 ELM Qwen3-14B]
    TH -->|S_hat<tau1| CLM[云端 CLM Qwen3-32B]
```

| 角色 | 位置 | 职责 |
|---|---|---|
| 设备 DLM（Qwen3-1.7B） | device（i5-12500H + RTX 3050） | 本地处理；同时提供 prefill 隐状态作查询表示 |
| 边缘 ELM（Qwen3-14B） | edge（RTX A6000） | 中档兜底 |
| 云端 CLM（Qwen3-32B） | cloud（2×RTX A6000） | 最强后盾；复杂/高风险查询 |
| 一致性预测器（MLP） | device（与 DLM 同侧） | 复用 DLM 隐状态，预测 Ŝ(x) |
| 阈值优化器 | 离线/在线 | 每簇 (τ1,τ2) BO 优化 |

### 系统级分层与关键抽象

- **端层** = DLM + 路由器（§I：*"a lightweight LLM (DLM) … is co-located with a query router"*）。
- **边层** = ELM；**云层** = CLM。
- **关键抽象**：把「是否值得交给更强模型」化为 **DLM 与更强模型响应的语义一致性预测** `Ŝ(x)`；「聚类 + 簇阈值」是查询异质性适配的核心。

### 数据视角（数据是什么、从哪来、到哪去）

| 数据 | 来源 | 去向 | 时点 |
|---|---|---|---|
| query + 固定指令 | 用户 | DLM prefill | 在线 |
| 隐状态 `h_T` | DLM prefill（末 token） | MLP 输入 | 在线 |
| reranker 相似度（Eq.3） | Qwen3-Reranker-4B | 一致性标签 | 离线 |
| 增强信号（Eq.4） | 正确性规则 / DeepSeek-V3 judge | 一致性标签 | 离线 |
| 一致性标签（Eq.5/6） | 融合 | MLP MSE 训练 | 离线 |
| 簇阈值 (τ1,τ2) | BO | 路由分派 | 离线 + 在线增量更新 |
| Acc/Latency/Cost 反馈 | 线上响应 | BO 效用（Eq.9） | 在线 |

### 关键设计决策与原因（引论文）

1. **语义一致性而非标量质量差**（§I Introduction）：*"Mapping rich, structured text outputs to a single scalar inevitably discards fine-grained semantic information"*——标量质量差会漏掉「同高分但语义不一致」的情形（Fig.5 例证）。
2. **复用 DLM prefill 隐状态**（§IV-B）：避免额外 encoder 或外部 embedding API 的算力/通信开销，适配实时移动场景。
3. **提示引导表示**（§V-C2）：固定指令引导 `h_T` 编码一致性信息，比无提示隐状态更准、比显式 CoT 路由更快。
4. **聚类 + 贝叶斯优化阈值**（§IV-D）：单一全局阈值无法适配异质查询/任务敏感性/分布漂移，簇级阈值 + 在线增量 BO 跟踪变化。
5. **成本用计算量口径**（§III-C）：激活参数 × token，MoE 用激活 37B（非全量 671B）。

### 训练 / 更新视图

- **离线**：构造一致性标签 → 训 MLP → K-means 聚类 + 每簇 BO 学 (τ1,τ2)（Algorithm 2 Lines 1–11）。
- **在线**：每积累固定数量新查询，对相关簇做**增量 BO** 更新阈值（Eq.10；§V-D1 用 200 请求窗验证 online 优于 static）。

## 第二部分 · 设计视图（模块/组件级设计）

### 模块职责与接口

| 模块 | 职责 | 关键接口 |
|---|---|---|
| 查询表示 | query → `h_T` | `encode(query) → h_T` |
| 一致性预测 | `h_T → Ŝ(x)` | `predict(h_T) → [0,1]`；`fit(代表, 标签)` |
| 聚类 | 表示空间分簇 + 定 K + 指派 | `kmeans`；`elbow_k`；`assign_cluster` |
| 效用 | 归一化延迟/成本 + 算 `U` | `utility(correctness, latency, cost)` |
| 阈值优化 | 每簇 BO 学 (τ1,τ2) | `optimize(obj) → (τ1,τ2)` |
| 路由 | 分数 + 阈值 → tier | `route(Ŝ, τ1, τ2) → tier` |

### 依赖方向

`路由 → 阈值优化 → 效用 → 结果（Acc/Latency/Cost）`；`阈值优化 → 聚类 → 表示`；`预测器训练 ← 一致性标签 ← reranker/judge`。表示（`h_T`）是「预测」与「聚类」的共享输入。

### 数据结构

- `Endpoint`：`tier` + `activated_params` + `base_latency_ms` + `per_token_latency_ms`。
- `Observation`：query + `representation`（`h_T`，可注入）。
- `TrainingSample`：表示 + `consistency` 标签 + 每 tier 的 `TierOutcome`（correctness/latency/n_tokens）。
- `RouteDecision`：`endpoint` + `tier` + `consistency` + `thresholds`。

### 扩展点

- 表示：`HiddenStateRepresenter`（真机 DLM prefill）/ 离线回退表示。
- 监督：真实 reranker + judge 替换注入标签。
- 归一化锚点、λ 权重（`λ1/λ2/λ3`）、网络条件（good/bad 档）。