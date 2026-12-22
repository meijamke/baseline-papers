# BABR 架构视图 + 设计视图（据架构方案 · arXiv 2612.02027）

> 本文档为 **B. 架构视图 + 设计视图**，依据 `plan.md`（论文），**不是据实现代码**。4+1 视图（据代码）见 `code-4plus1.md`。

## 第一部分 · 架构视图（系统级结构与抽象）

### 视图说明

描述 BABR 作为「多阶段级联 LLM 路由 + 有限样本证书」系统的静态结构：路由图拓扑、端/云/人三层、数据流向、训练/证书闭环。受众 = 架构师 / 部署方。

### 系统上下文 / 角色与边界

```mermaid
flowchart TD
    Q[query] --> R[Router（BABR 策略）]
    R -->|commit| DONE[final automated answer]
    R -->|continue j| M[后继模型 j]
    M -->|输出 + 特征| R
    R -->|defer| H[human reviewer]
    subgraph T[模型图 DAG]
        direction LR
        A[Llama-3.2-3B] --> B[Qwen3-14B] --> C[Llama-3.3-70B] --> G[GPT-5.4 cloud]
        A -.skip.-> C
        A -.skip.-> G
        B -.skip.-> G
    end
```

| 角色 | 位置（相对） | 职责 |
|---|---|---|
| 请求者 | 外部 | 提交 query |
| BABR 策略（router） | 服务编排层 | 每模型调用后决定 commit/continue/defer |
| 本地模型（3B/14B/70B） | 本地（A10 GPU，4-bit） | 逐级回答；低成本、逐步变强 |
| 云端模型（GPT-5.4） | cloud（API） | 最强后盾；按 token 计费 |
| 人工 reviewer | 人工 | 最终的 deferral 兜底 |

### 系统级分层与关键抽象

- **本地层** = 3B/14B/70B 级联（fixed chain 或 skip DAG）；**云层** = GPT-5.4；**人工层** = deferral 扣。
- **关键抽象**：「路由 = 轨迹成本最优的约束控制」。决策不只看当前答案风险，还看**任何合法 continuation 是否值得其轨迹成本**（abstract：*"whether any legal continuation is worth its trajectory cost"*）。
- **固定 chain 是 skip-connected DAG 的特例**（两者共享同一约束部署目标，只差合法 continuation 动作集）。

### 数据视角（数据是什么、从哪来、到哪去）

| 数据 | 来源 | 去向 | 时点 |
|---|---|---|---|
| query + 静态特征 | 请求方 | 策略特征 `F_s` | 在线 |
| 每模型缓存输出 + 置信信号（conf/uncertainty/entropy/margin） | 各模型预生成并缓存 | commit-risk 预测器 | 离线（拟合）/在线（预测） |
| 正确性标签 | 参考答案（MMLU option-letter / HotpotQA normalized EM） | risk 预测器拟合 + 证书 | 离线 |
| `p_s`（校准后 commit-risk） | CalLogit + isotonic 校准 | Bellman 价值递归 | 离线 |
| continuation value `g_{s→j}` | ridge 回归（仅路径特征） | Bellman 决策 | 离线 |
| 对偶价 `(μ,ν)` 阶梯 | 边界搜索 | 冻结候选策略类 | 离线（Phase 1） |
| 证书（CP 区间） | `D_cert` 一次计数 | 部署证书 | 离线（Phase 2） |

数据泄漏边界：**fit / opt / cert / test 四分割**（§Experiments，每 seed 随机分配），risk 预测器在其自己训练折上不得打分（Phase 1 在 `D_fit` 留出折上 out-of-fold 评估）。

### 关键设计决策与原因（引论文）

1. **轨迹成本而非单次调用成本**（Abstract）：*"The relevant cost measure is hence not the cost of any single model invocation but the cumulative trajectory cost"*。
2. **质量作约束不作自由轴**（§Problem）：选择性风险 ≤α 防止「不安全提前 commit」，自动化覆盖 ≥κ 防止「过度转人工把负担平移而非削减」。
3. **continuation-aware**而非 risk-only（Abstract 贡献 ii）：避免在「升级也无益」的查询上浪费昂贵调用。
4. **边界自适应对偶搜索**（§Boundary-adaptive）：固定 coverage-price 阶梯、自适应 risk-price 探测，把有限候选预算花在证书相关的转移上。
5. **独立一次性证书**（Theorem 3）：证书结果不需结构性假设、不需正确指定的 risk/continuation 模型。

### 训练 / 更新视图

- **两阶段离线**：Phase 1（generate）在 `D_fit` 留出折上做对偶边界扫描并**冻结**候选类；Phase 2（select）在 `D_opt` 上按动作向量去重、选最小成本可准入策略，再在 `D_cert` 上一次性证书。
- **无在线更新**：证书是一次性的部署前验证。

## 第二部分 · 设计视图（模块/组件级设计）

### 模块职责与接口

| 模块 | 职责 | 关键接口 |
|---|---|---|
| 拓扑 | 路由 DAG（start + successors）与状态枚举 | `reachable_states`；`succ_by_cost` |
| 风险预测 | 每路径状态校准后的 `p_s` | `fit_risk_predictors`；`predict` |
| Bellman DP | 反向价值递归 + 前向模拟 | `train_dp`；`simulate` |
| 对偶搜索 | 边界生成 + 证书感知选择 | `generate`；`select` |
| 证书 | Clopper–Pearson 单侧区间 | `certificate` |
| 准入规则 | 决定候选策略是否可准入 | `admits` |

### 依赖方向

`策略生成 → 风险预测 → 特征/标签`；`策略生成 → Bellman DP → continuation 回归`；`选择/证书 ← 模拟器计数`。拓扑与成本台账是全局只读输入。

### 数据结构

- `Topology`：`{name, start, successors: {node: (next...)，...}}`。
- `Query`：`{query_id, features: {signal: float}, labels: {wrong_<m>: 0/1}}`（labels 仅离线）。
- `Step` / `RouteDecision`：`commit|continue|defer` 步 + 最终 `commit_<m>`/`defer_human` + 轨迹成本 + 路径签名。
- `TopoPolicy`：`(topo, μ, ν, α, h, cont: {(state,model): regressor})`。
- `Frame`：列式存储（列名 → 1-D array），pandas DataFrame 的离线替身。

### 扩展点

- 拓扑：fixed chain ↔ skip DAG（`Topology.successors`）。
- 准入规则族：`widthcap` / `widthrisk` / `empirical` / `eps` / `tau` 等。
- 成本台账：换模型/换 `r_A10` / 换 `m`（human deferral 倍率）。