# Structure-Aware-Uncertainty 架构视图 + 设计视图（据架构方案 · arXiv 2612.22031）

> 本文档为 **B. 架构视图 + 设计视图**，依据 `plan.md`（论文），**不是据实现代码**。4+1 视图（据代码）见 `code-4plus1.md`。

## 第一部分 · 架构视图（系统级结构与抽象）

### 视图说明

描述「结构感知不确定度 → 端/云 coding-agent 路由」的系统结构：本地 open-weight LLM 解码时产出逐 token 概率 → 三阶段管线组织成结构感知表示 → 29 特征 → LR+RF 风险预测器 → 无监督对齐 + 阈值 → 端/云指派。受众 = 架构师 / 集成方。

### 系统上下文 / 角色与边界

```mermaid
flowchart LR
    U[用户/仓库 issue] --> AG[coding agent 主循环<br/>本地 open-weight LLM 14B–35B]
    AG -->|逐 token logprobs| P[三阶段管线<br/>token熵→行聚合→AST结构]
    P --> F[29 特征]
    F --> R[LR+RF 组合预测器<br/>风险分 0..1]
    R -->|无监督对齐| A[风险对齐 + 阈值 10/25/50%]
    A -->|风险>阈值?| C[云端 GLM-5.3]
    A -->|否则| L[本地 LLM]
    C --> AG
    L --> AG
```

| 角色 | 位置 | 职责 |
|---|---|---|
| 本地 open-weight LLM | 端（vLLM 本地推理，14B–35B） | 承担浏览/命令行/低风险编辑；解码时产出逐 token 概率分布 |
| 云端 GLM-5.3 | 云（API） | 只处理被路由的高风险 Python patch |
| 结构感知管线（Stage ①②③） | 端侧预处理 | token 熵 → 行 upper-quantile → AST(type×depth×rdepth) |
| 特征工程 | 端侧 | 29 特征（8 全局 + 9 cell + 12 轴向） |
| 风险预测器（LR+RF） | 端侧 | 函数级错误概率打分 |
| 无监督对齐 + 阈值 | 端侧 | 把 agent patch 风险对齐到函数级分布并选预算阈值 |

### 系统级分层与关键抽象

- **端层** = 本地 open-weight LLM + 全部「不确定度→特征→打分→路由」逻辑；**云层** = GLM-5.3 仅出高风险 patch。
- **关键抽象**：把「谁做」化为**结构感知不确定度 → 风险分 → 阈值路由**。核心是把 token 熵按 AST 结构（type×depth×rdepth）**分舱聚合**，让 predictor 能把无信息的高基线熵（注释/文档）与有信号的执行行熵（条件/循环头）区分开（§II/§IV-A/B）。

### 数据视角（数据是什么、从哪来、到哪去）

| 数据 | 来源 | 去向 | 时点 |
|---|---|---|---|
| 生成代码 + 逐 token 概率 | 本地 LLM 解码 | 三阶段管线 | 在线 |
| 逐 token 熵 `H_t` | Stage ① | 行级聚合 | 在线 |
| 行度量 + AST 结构 | Stage ②③ | 29 特征 | 在线 |
| 29 特征向量 | 特征工程 | LR+RF 预测器 | 在线 |
| 风险分 [0,1] | 预测器 | 无监督对齐 | 在线 |
| 对齐风险 + 阈值 | 分位数对齐 | 端/云指派 | 在线 |
| 端/云指派 | 路由规则 | coding agent（继续执行） | 在线 |
| benchmark 标签 | 隐藏测试/judge | 训练/评测（正确二值） | 离线训练 |

### 关键设计决策与原因（引论文）

1. **分舱（cell）聚合而非全局聚合**（§II/§IV-A）：*常规语法 token 会稀释不确定度*，用 AST 结构把行按 (type, depth, reverse depth) 分舱再取上分位（P75–P95）封存执行行的错误信号——这是「结构感知」区别于朴素 entropy 的要点。
2. **上分位（upper-quantile）聚合**（式(2)）：取 P75/P90/P95/Max 而非均值，扛高基线 token 稀释。
3. **反深度 reverse depth**（式(3)）：`depth_max − depth`，把「离块尾多远」也作为结构轴，使同深度的不同位置可区分。
4. **LR+RF 取平均**（§IV-C）：两种预测器互补，做 per-model（同一份特征各训一个）以对抗模型特异偏差。
5. **无监督对齐跨尺度迁移**（§IV-D）：函数级（整函数）与 agent patch（短编辑）的特征分布不同，用无标签 patch 的分位数映射对齐，避免为 agent 场景再标注。
6. **预算阈值而非成本优化**（§IV-D2）：阈值取对齐后风险的固定分位（10%/25%/50%），成本作为路由效率报告，不进优化目标。

### 训练 / 更新视图

- **预测器有监督训练**：函数级程序 + 二值正确性标签（§III-B 由测试运行产生），per-model 各训一个 LR 与一个 RF。
- **评分时冻结**：cell CDF 参考（`CellStats`）与预测器训练后冻结；对齐 mapping 由少量无标签 agent patch 现算，不更新预测器权重。
- RQ4 迁移**无监督**：不为 agent 场景重新标注，只做分位数对齐。

## 第二部分 · 设计视图（模块/组件级设计）

### 模块职责与接口

| 模块 | 职责 | 关键接口 |
|---|---|---|
| token 熵 | 逐 token 全词表 Shannon 熵 | `shannon_entropy(probs) → H_t` |
| token→行对齐 | 把 token 流按换行对齐到每行熵列表 | `align_tokens_to_lines(source, tokens)` |
| AST 结构 + 行度量 | 每非空行 LineRecord（type/depth/rdepth + 6 度量） | `analyze(source, line_entropies) → [LineRecord]` |
| 语句分类 | Table I 11 类语句 + depth/rdepth 分箱 | `statement_type_of(node)` / `depth_bin(depth)` |
| 特征工程 | 29 特征 + cell CDF 参考 | `compute(records, tokens, cell_stats)` / `build_cell_stats` |
| 风险预测器 | LR/RF/Combined，fit + predict_risk | `RiskPredictor.fit/predict_risk` |
| 无监督对齐 + 阈值 | 分位数映射 + 阈值分位 | `build_alignment` / `select_threshold` |
| 端/云指派 | 风险 → endpoint | `RoutingPolicy.route(x) → RouteDecision` |

### 依赖方向

`生成代码+logprobs → 三阶段管线 → 29 特征 → 预测器 → 对齐/阈值 → 路由`；预测器依赖 cell CDF 参考（`CellStats`），对齐依赖训练集特征分布与无标签 agent patch 特征分布；路由依赖对齐后的风险。**无反向依赖**：预测器不依赖具体 benchmark，端/云 endpoint 只是输出标记。

### 数据结构

- `LineRecord`：`line_no / text / statement_type / depth / reverse_depth / entropies / mean / median / p75 / p90 / p95 / max`。
- `cell_key`：`(statement_type, depth_bin, reverse_depth_bin)`。
- 29 维特征向量（`FEATURE_NAMES` 定序）：8 全局 + 9 cell 分位 + 12 轴向。
- `CellStats`：训练集拟合的 per-cell CDF 参考（冻结）。
- 路由结果：`RouteDecision { risk, endpoint ∈ {local, cloud}, routed }`。
- 训练样本：`ScoredProgram { source, line_entropies, label }`。

### 扩展点

- **预测器**：`RiskPredictor` 是接口，接官方 sklearn/复现包模型只需实现 `fit`/`predict_risk`。
- **token 熵源**：`shannon_entropy` 是纯函数，接真实 LLM 只在解码侧取 logprobs 传入。
- **语句分类/分箱**：`taxonomy.py` 可扩展新语句类型或深度分箱粒度。
- **对齐与阈值**：阈值分位（10%/25%/50%）与对齐参考样本均可注入。