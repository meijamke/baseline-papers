# PACE 架构方案（据论文 · arXiv 2609.10372）

> *PACE: Perceived-Latency-Aware Cascading Service Routing and Filler Control for QoE-Efficient Retrieval-Augmented Dialogue Serving*。
> 本文档为 **A. 架构方案**，据论文（notes/2609.10372-PACE.md + 原文章节/式号），不涉及实现代码。
> 注意：PACE 是 **RAG 对话服务路由**（服务质量/体验路由），非模型级路由。

## 1. 路由算法与路由思想

### 1.1 决策单元

**per-request**。每个对话请求在**三级答案来源**间级联：L0 语义缓存 / L1 检索直接返回 / L2 纯 LLM；并联合决定 **是否启动 filler** + **latency-aware 等待预算**。

### 1.2 输入信号

请求观测（query、cache 相似度分、检索相关分、已耗时）+ **在线负载信号**（TTFT 采样、到达时间戳）。负载指数 `λ = clip(0.7·z(TTFT̂) + 0.3·z(r))`（Eq.6，TTFT 锚 [1,4]s、速率锚 [0,8]req/s）。

### 1.3 打分 / 预测方式

**无离线拟合参数**（论文明言 *"no parameters are fitted offline"*）：缓存/检索分数由编码器+向量库给出，路由阈值由在线负载指数按仿射律调制（Eq.7/8）；filler 启动由「最近即时路径占比」无记忆先验决定（Eq.9）；波动性由词法先验分类（Eq.11）。

### 1.4 路由规则

三级级联（§III-B）：`cache_score ≥ θ_cache → L0`；否则 `retrieval_score ≥ θ_direct → L1`；否则 `L2`。阈值在线随负载收放（Eq.7/8），并受**稳态门控**（adaptive kill switch）保护（§III-C）。filler 是**投机性**的：先于路径结果启动，命中即时路径即取消（§III-B）。

### 1.5 训练信号 / 目标函数

- **目标**：最小化**感知延迟 PTFR**（Perceived Time-to-First-Response，Eq.1），受质量与成本约束（Eq.4 约束规划）——*"quality–delay–cost trade-off, not pure latency minimization"*。
- **在线估计**：TTFT 的 EWMA（Eq.5）、到达率窗口（sliding window）。
- **形式性质**（§III-F，Propositions 1–7）：单调放宽最优、仿射律一阶最优、负载指数权重、在线估计稳定、filler 启动为 Bayes 阈值规则、TTL 准入给出可控陈旧界、稳态门控等价。

### 1.6 失败模式与降级

- 检索超时 2.5s + 60s 熔断 → 回退 L2（§III-G）。
- 阈值被 operator 区间钳制，不越质量包络（§III-C）。
- filler 受 prompt 侧规则 + 输出过滤约束，控制 filler–answer 冲突率（§III-D）。

### 1.7 质量 / 成本 / 延迟口径（引原文）

- **质量**：§IV-C——*"Answer quality is scored by an LLM-as-judge protocol … on a fixed rubric. Three hundred items were double-blind human-scored for calibration."*；另含 cache error rate、filler–answer conflict rate。
- **成本**：§IV-C——*"LLM tokens and filler-model calls per request (from API counters)…"*；引言 *"the constraint pair is answer quality and token cost"*。实质 = **纯货币 $/token（约束项，非目标）**。
- **延迟**：**(A) 独立轴且为主目标**——§III-A *"formalizes Perceived Time-to-First-Response (PTFR) as an explicit QoE objective and minimizes it under quality and cost constraints"*；PL（perceived latency，Eq.2）在 P50/P95/P99 报告。**成本不含延迟**（token/dollar cost 逐字无 latency/delay/RTT/time 作成本字眼）。

> 帕累托维度 = **质量(LLM-judge) × 延迟(PTFR/PL，主目标) × 成本(token/$，约束) 三维**；延迟为独立目标轴。部署于人形机器人汽车销售对话服务（edge 端机器人 + 云端 LLM/检索）。

## 2. 关键定义速查

| 符号 | 定义 | 出处 |
|---|---|---|
| PTFR | `t_emb + t_route + t_path`（感知首应延迟） | Eq.1 |
| PL | filler 显示时 `min(t_f, t_i)`，否则 `t_i` | Eq.2 |
| `θ_cache, θ_direct` | 缓存/检索直返阈值 | Eq.7/8 |
| `TTFT̂` | TTFT 的 EWMA（α=0.3，冷启动 1.5s） | Eq.5 |
| `λ` | 负载指数 | Eq.6 |
| `s` / `B` | filler 启动（`1[P(inst)≤0.7]`）/ 等待预算 | Eq.9 / Eq.10 |
| volatile / TTL | 波动性分类 / 易变类 TTL=3600s | Eq.11 |
| `min E[PL] s.t. E[Q]≥Q0, E[C]≤C0` | 约束规划目标 | Eq.4 |