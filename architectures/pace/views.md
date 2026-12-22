# PACE 架构视图 + 设计视图（据架构方案 · arXiv 2609.10372）

> 本文档为 **B. 架构视图 + 设计视图**，依据 `plan.md`（论文），**不是据实现代码**。4+1 视图（据代码）见 `code-4plus1.md`。

## 第一部分 · 架构视图（系统级结构与抽象）

### 视图说明

描述 PACE 作为「RAG 对话服务框架」的系统级结构：三级级联 + filler 联合控制器 + 波动感知缓存准入，及其在线闭环。受众 = 架构师 / 服务运维方。

### 系统上下文 / 角色与边界

```mermaid
flowchart LR
    REQ[请求流] --> R[PACE 服务<br/>load-adaptive cascading router]
    R -->|cache_score>=theta_cache| L0[L0 语义缓存]
    R -->|retrieval_score>=theta_direct| L1[L1 检索直返]
    R -->|否则| L2[L2 纯 LLM<br/>cloud]
    F[filler 控制器] -.投机启动.-> R
    R -.即时路径.->|cancel| F
    C[缓存准入<br/>volatility-aware] --> L0
```

| 角色 | 位置 | 职责 |
|---|---|---|
| 对话客户端 / 机器人 | edge 端 | 发起请求，展示 filler 首帧 |
| PACE 服务（router） | edge 服务编排 | 在线收放阈值、三级级联、联合 filler 控制 |
| L0 语义缓存 | edge（缓存） | 命中即答；易变类短 TTL |
| L1 检索 | edge（向量库 + 检索器） | 检索直返 |
| L2 纯 LLM | cloud（DeepSeek chat，CoT 关闭） | 兜底生成 |
| filler 模型 | edge（小模型，≤20 token） | 占据等待窗口 |
| 插桩 | 全链路 | 每请求写 JSON 日志（路径/分阶段延迟/PTFR） |

### 系统级分层与关键抽象

- **edge 层** = 机器人/客户端 + PACE 路由 + 缓存/检索/filler；**cloud 层** = L2 LLM。
- **关键抽象**：把「服务体验」形式化为**可最小化的显式 QoE 目标 PTFR**（§III-A），再以「负载指数 → 阈值仿射调制」实现**在线顺序策略**（非离线静态配置，§III-A：*"an online sequential policy rather than an offline-tuned static configuration"*）。
- **路由与填充是一个控制器**（§III-A：目标不可分），通过共享状态（即时路径先验）形成反馈环（§III-A worked example）。

### 数据视角（数据是什么、从哪来、到哪去）

| 数据 | 来源 | 去向 | 时点 |
|---|---|---|---|
| query | 客户端 | 编码 → cache lookup + 检索（单次 embedding 共享） | 在线 |
| cache_score / retrieval_score | 编码器 + 向量库/检索器 | 三级级联比较 | 在线 |
| TTFT 采样 | L2 完成事件 | EWMA（Eq.5） | 在线 |
| 到达时间戳 | 每次请求 | 速率窗口 + 负载指数（Eq.6） | 在线 |
| 负载指数 λ | 在线估计 | 阈值仿射调制（Eq.7/8） | 在线 |
| P(inst) 先验 | 最近 N 次路径结果 | filler 启动（Eq.9） | 在线 |
| 波动类标签 | 词法先验 | 缓存 TTL/准入（Eq.11） | 在线 |
| 每请求 JSON 日志 | 插桩 | 评测/metrics | 在线→离线 |

### 关键设计决策与原因（引论文）

1. **感知延迟（首应）优先于吞吐**（§I）：*"the delay before the user sees the first substantive reply … largely determines whether the conversation continues"*。
2. **三级级联 + filler 联合而非各管各的**（§I）：cascading 管成本、semantic caching 管命中、adaptive retrieval 管质量，PACE 首次把「答案来源」与「等待窗口内容」联合控制。
3. **无离线拟合参数**（§III-C）：仿射律只依赖在线信号，可跨域迁移（不依赖新域校准语料）。
4. **单次 embedding 共享**（§III-B）：cache lookup 与 retrieval search 共用一个 embedding，L0 命中则完全跳过检索。
5. **filler 投机启动、即时路径取消**（§III-B）：filler 永不延迟即时答案。

### 训练 / 更新视图

- **无训练**（规则控制器）。**在线适应**：TTFT EWMA + 到达率窗口 → 负载指数 → 阈值仿射调制；稳态门控决定 adaptive vs static 模式。
- 校准：质量/成本/延迟在 75,000 条插桩请求 + 十条 arm 的单一测量运动上评估（§IV）。

## 第二部分 · 设计视图（模块/组件级设计）

### 模块职责与接口

| 模块 | 职责 | 关键接口 |
|---|---|---|
| 负载监控 | TTFT EWMA + 到达率 → 负载指数 λ | `observe_ttft`；`observe_arrival`；`load_index` |
| 阈值控制器 | λ → (θ_cache, θ_direct) + 稳态门控 | `current(now, λ) → Thresholds` |
| 级联路由 | 三级级联选择 + endpoint 映射 | `_cascade`；`_select` |
| filler 控制器 | 启动 `s` + 预算 `B` + 路径记录 | `launch`；`budget`；`record_path` |
| 缓存准入 | 波动分类 → TTL/准入 | `classify`；`store`；`lookup` |
| 打分提供 | 编码/相似度/相关性（可注入） | `cache_similarity`；`retrieval_relevance` |
| 延迟模型 | PTFR/PL/coverage/约束判定 | `path_latency`；`perceived_latency`；`constraints_satisfied` |

### 依赖方向

`PaceRouter → {LoadMonitor, ThresholdController, FillerController, latency}`；`阈值 ← 负载指数`；`filler 启动 ← P(inst) 历史`。路由与 filler 通过 `record_path` 共享状态形成反馈环。

### 数据结构

- `Level`：`CACHE / RETRIEVAL / LLM`（枚举）。
- `Endpoint`：`level` + `latency_s` + `cost_tokens`。
- `RequestSignal`：query + `cache_score` + `retrieval_score` + `elapsed_s`。
- `Thresholds`：`cache`/`direct` + 模式（adaptive/static）。
- `RoutingDecision`：`level`/`endpoint`/`filler_launched`/`filler_shown`/`waiting_budget_s`/`ptfr_s`/`perceived_latency_s`/`load_index`。

### 扩展点

- `ScoreProvider`（真实编码器/向量库/检索器注入点）。
- `Filler`（真实 filler 模型首帧时间注入点）。
- `VolatilityClassifier`（跨域换词典）。