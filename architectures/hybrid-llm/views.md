# Hybrid-LLM 架构视图 + 设计视图（据架构方案 · arXiv 2404.14618）

> 本文档为 **B. 架构视图 + 设计视图**，依据 `plan.md`（论文），**不是据实现代码**。
> 4+1 视图（据代码）见同目录 `code-4plus1.md`。

## 第一部分 · 架构视图（系统级结构与抽象）

### 视图说明

本视图描述 Hybrid-LLM 作为「edge-cloud 查询路由」系统时的静态结构：有哪些角色/层、各自边界与职责、数据如何流动、以及关键设计决策。受众 = 架构师 / 集成方。

### 系统上下文 / 角色与边界

```mermaid
flowchart LR
    U[消费者 / 平台 owner] -->|query x| R[Router 编码器]
    R -->|score > τ ?| D{路由决策}
    D -->|easy| S[小模型 S<br/>edge 端: laptop/smartphone]
    D -->|hard| L[大模型 L<br/>cloud API]
    S -->|response S(x)| OUT[返回响应]
    L -->|response L(x)| OUT
```

角色与边界：

| 角色 | 位置 | 职责 |
|---|---|---|
| **消费者** | edge 端 | 提交 query；本地托管小模型；hard query 才调云端 API（§1、图 2） |
| **平台 owner** | cloud 后端 | 在多个后端 LLM 间自动路由以省成本、维持质量（§1） |
| **Router** | 与 consumer 同侧（或后端） | 对每个 query 预测「easy 概率」，按阈值二值分派 |
| **小模型 S** | edge 端（laptop/smartphone） | 服务 easy query（低质量、低成本） |
| **大模型 L** | cloud（API） | 服务 hard query（高质量、高成本） |

### 系统级分层与关键抽象

- **端层** = 小模型 `S` + Router（consumer 侧，§1 "route easy queries to small models hosted on their edge devices … and only call the API for the more complex queries"）。
- **云层** = 大模型 `L`（API）。
- **关键抽象**：`H(x)`（quality gap）把「路由」化为「估计小模型能否追平大模型」的**单标量概率**；阈值 `τ` 是唯一的质量/成本旋钮。
- **无中间 edge 层**：仅「端-云」两档二值拓扑。

### 数据视角（数据是什么、从哪来、到哪去）

| 数据 | 来源 | 去向 | 时点 |
|---|---|---|---|
| query `x` | 用户 | Router → 选中模型 | 在线 |
| 响应 `S(x)` / `L(x)` | 两模型对 `x` 各生成 | BART score 打分 → 构造标签 | 离线（训练） |
| BART score `q(z)` | BART score 模型 | 标签 `y^det/y^prob/y^trans` | 离线 |
| 训练标签 | 上述打分 | Router BCE 训练 | 离线 |
| router score | Router 对 `x` 前向 | 与阈值 `τ` 比较 → 分派 | 在线 |
| 阈值 `τ` | 用户在 calibration 集上选 | 路由决策 | 在线（可调） |

### 关键设计决策与原因（引论文）

1. **质量用 BART score 而非 GPT-ranking**（§2.3）：*"(1) it is inexpensive to compute in comparison to LLM-based metrics such as GPT-ranking, and (2) it has been shown … that this metric correlates well with the ground truth"*。
2. **每查询单次 LLM 调用**（§2.1）：与 ensemble / cascade（单查询多模型）划清界限，控制计算开销。
3. **成本弃绝对口径、改占比代理**（§2.3）：绝对成本受 prompt 模板/硬件/网络等 confounder 影响、且不同平台关注不同指标，故用「路由到小模型占比」作统一效率代理。
4. **Router 用编码器 + 单次前向**（§3）：*"a single pass of the query through it is sufficient to generate the score"*，路由开销可忽略（§4.4）。
5. **概率标签吸收解码随机性**（§3.2）：LLM 非确定性生成 → 用多采样软标签。

### 训练 / 更新视图

- **离线训练**：在 MixInstruct 代表性查询上，用 BART score 构造三种标签 → 训练 DeBERTa router（BCE）。
- **在线更新**：**无需重训**——测试时只调阈值 `τ`（§4.5），用小型 calibration 集推荐默认阈值；router 参数保持不变。
- 泛化：router 对「quality gap 与训练对强正相关」的新模型对可迁移（§4.7）。

## 第二部分 · 设计视图（模块/组件级设计）

> 本部分据架构方案（论文）描述「应有的」模块契约，不描述实现代码（实现见 `code-4plus1.md`）。

### 模块职责与接口

| 模块 | 职责 | 关键接口 |
|---|---|---|
| 编码器（Router backbone） | query → 稠密表示 → score（估计 `Pr[H(x)≥0]`） | `encode(x) → h`；`score(x) → [0,1]` |
| 标签构造 | 由 `q(S(x))`/`q(L(x))` 生成三种标签 | `det_labels / prob_labels / trans_labels(t)`；`select_t*(...)` |
| 训练器 | BCE 全批量优化编码器权重 | `fit(queries, labels)` |
| 路由决策 | score 与阈值比较，输出选中模型 | `route(x, τ) → S|L` |
| 阈值扫描 | 在 calibration 集上评估不同 τ 的 cost advantage / 质量 | `sweep(τ list) → (cost advantage, quality)` |

### 依赖方向

`route → score → encode`（路由依赖打分，打分依赖编码器）；`fit ← labels ← BART score`（训练反向依赖标签构造）。编码器是实现「路由」与「训练」的共享核心。

### 数据结构

- `query`: 文本 `x`。
- `response`: 模型输出文本 `z`。
- `quality`: 标量 `q(z)`。
- `label`: 标量 `y ∈ [0,1]`（三类标签之一）。
- `score`: 标量 `∈ (0,1)`。
- `threshold`: 标量 `τ`。

### 扩展点

- 换模型对（§4.7 泛化）：以 quality-gap 相关性判定 router 能否迁移。
- 任务感知路由（§5 future work (1)）：给 router 补 task label 等信号。
- 多模型/负载均衡（§5 future work (2)）：从二值扩展到多模型。
