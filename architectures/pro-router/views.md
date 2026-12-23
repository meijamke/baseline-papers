# Pro-Router 架构视图 + 设计视图（据架构方案 · arXiv 2608.28726）

> 本文档为 **B. 架构视图 + 设计视图**，依据 `plan.md`（论文），**不是据实现代码**。4+1 视图（据代码）见 `code-4plus1.md`。

## 第一部分 · 架构视图（系统级结构与抽象）

### 视图说明

描述 Pro-Router 作为「边缘-云端两层、token-aware 渐进路由」系统的静态结构：请求流向、边缘/云分层、路由信号数据流、离线训练与在线 serving 两条链路。受众 = 架构师 / 部署方。

### 系统上下文 / 角色与边界

```mermaid
flowchart LR
    Q[多模态请求<br/>文本/单图/多图] --> S[边缘小模型 MSLM<br/>GPU 解码 + logprobs]
    S --> V[token-aware verifier<br/>读 per-token 4 特征]
    V -->|p >= tau ship| DONE[返回小模型答案]
    V -->|p < tau escalate| L[云端大模型 MLLM]
    L --> DONE2[返回云端答案]
    P[pre-scorer<br/>TF-IDF+图像数+长度] -.只排序不决定.-> S
```

| 角色 | 位置 | 职责 |
|---|---|---|
| 边缘小模型 MSLM（Qwen2.5-VL-7B 等） | edge（GPU） | 先解码；输出答案 + per-token log-probs |
| token-aware verifier | edge（与 MSLM 同侧） | 读 log-probs → 置信 `p`，决定 ship/escalate |
| pre-scorer | edge | 可选，TF-IDF+图像数+长度排序/引导，不决定 |
| 云端大模型 MLLM（Qwen2.5-VL-72B） | cloud | 最强后盾；escalate 后重答 |
| 自适应 serving | edge/cloud 调度层 | EMA 吞吐、批量调度、双缓冲、KV 准入+背压 |

### 系统级分层与关键抽象

- **边缘层** = MSLM + verifier + pre-scorer（渐进路由的第一跳）。
- **云层** = MLLM（escalate 兜底）。
- **关键抽象**：「路由 = 用边缘解码的 token 级信号预测『小模型答案是否正确』」。决策复用边缘解码 log-probs，**无第二次模型生成、无额外 encoder**，故信号时延极低（2–3ms）。
- **自适应 serving**（论文原版）：按实测吞吐批量派发、EMA 吞吐估计、双缓冲、KV-cache 占用准入控制 + 背压。

### 数据视角（数据是什么、从哪来、到哪去）

| 数据 | 来源 | 去向 | 时点 |
|---|---|---|---|
| 多模态 prompt（文本+图像） | 请求方 | 边缘 MSLM 解码 | 在线 |
| per-token log-probs（top-20） | 边缘 MSLM 解码 | verifier 4 特征 `[T,4]` | 在线 |
| 置信 `p` | verifier sigmoid | 阈值比较（ship/escalate） | 在线 |
| correctness 标签（LLM judge vs gold） | 评测 | verifier 训练（AUARC） | 离线 |
| pairwise 标签（win/tie vs 大模型） | 评测 | verifier 训练（AUACC） | 离线 |
| ship-rate/min-acc/max-loss | 校准集 | τ 阈值拣选 | 离线 |
| 吞吐/TTFT/RTT 观测 | serving 运行时 | 自适应调度 | 在线 |

### 关键设计决策与原因（引论文）

1. **token-aware 而非请求级**（Abstract）：读每 token 采样分布，捕捉「确定性高 vs 犹豫」的细粒度信号，比请求级 scorer 更快（2–3ms vs 47–119ms）且无需第二次生成。
2. **pre-scorer 只排序不决定**（notes 存疑③）：排序缓冲/引导批次，决定权全在 verifier，避免预打分器噪声直接误判。
3. **渐进两层而非端边云三层**：边缘 GPU 小模型 + 云端大模型；无设备层。
4. **质量回收（PGR）作为核心收益口径**（§Evaluation）：度量「相对只用小模型的增益占『小模型→大模型全量升级』增益的比例」，而非绝对精度。
5. **自适应 serving 而非静态分流**：EMA 吞吐 + 批量调度 + KV 准入，跟踪负载与网络（RTT）变化。

### 训练 / 更新视图

- **离线**：小模型答案上训 verifier（correctness + pairwise 标签）→ 校准集上拣选 τ。
- **在线**：serving 侧自适应（吞吐/批量/缓存），但 verifier 权重与 τ **不在线更新**（释出权重只训于 Qwen2.5-VL-7B，换模型需重新 calibrate/train）。

## 第二部分 · 设计视图（模块/组件级设计）

### 模块职责与接口

| 模块 | 职责 | 关键接口 |
|---|---|---|
| 特征构造 | log-probs → `[T,4]` 特征 | `from_token_logprobs(chosen, top)`；`from_openai(resp)` |
| verifier | `[T,4] → p`（2 层 transformer → sigmoid） | `score(features) → [0,1]` |
| 阈值/校准 | 选 τ（ship-rate / min-acc / max-loss） | `threshold_for_*(scores[, labels])` |
| 路由 | `p vs τ → tier` | `chat(messages) → RouteResult` |
| pre-scorer | 排序/引导（不决定） | `prescore(query) → score` |
| serving 调度 | EMA 吞吐/批量/KV 准入 | 论文 serving 管线 |

### 依赖方向

`路由 → 阈值 ← 校准`；`路由 → verifier → 特征 ← log-probs`；`verifier 训练 ← correctness/pairwise 标签`。pre-scorer 与 verifier 并列、只给排序提示，不进入 ship/escalate 判定。

### 数据结构

- `log-probs`：per-token `{logprob, top_logprobs[top-20]}`（OpenAI 风格）。
- `features`：`[T, 4]` float 数组（4 特征列）。
- `RouteResult`：`text / tier ∈ {small, large} / score / threshold / small_latency_s / large_latency_s / prescore`。

### 扩展点

- 特征 top-k：`top_logprobs=20` 固定（换 `k` 会偏移熵列与分数）。
- 阈值策略：ship-rate / min-accuracy / max-loss 三种口径。
- 小模型：verifier 权重只训于 Qwen2.5-VL-7B，换模型须重训/重校准（不可迁移）。
