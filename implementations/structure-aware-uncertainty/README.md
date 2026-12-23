# Structure-Aware-Uncertainty（arXiv 2612.22031）离线参考实现

本目录实现论文 *Structure-Aware Uncertainty in LLM Code Generation: From Error
Prediction to Agentic Routing*（arXiv 2612.22031，cs.SE，2026-12-14 · §3.4 综合分
26 · 第 10）**结构感知不确定性路由**算法的**离线、纯 Python、可测试**参考实现。
它是 `DeviceRouterBench` 基线之一（issue #68，P1 待办第 5 顺位），范式为**端-云
coding-agent 路由**：读本地 open-weight LLM 生成时的逐 token 概率分布，把
「结构感知不确定度」映射为**端/云指派**，只把高风险的 Python patch 交给更强的
云端 LLM（GLM-5.3）。

## 〇、复现包接入尝试（4open.science，未成功）

论文正文给出的复现包是匿名 4open.science 仓库（非 GitHub）：

- `https://anonymous.4open.science/r/Structure-aware-uncertainty-FBD3/`

工单要求**先尝试下载/验证复现包可运行**。本 worker 环境实测（2026-12-22），该
仓库是 4open.science 的 "Anonymous Github" 前端，仓库内容经需登录的后端 API
读取，**无法无认证下载**：

| 步骤 | 命令/请求 | 结果 |
|---|---|---|
| git 克隆（三种 URL 形态） | `git ls-remote https://anonymous.4open.science/r/Structure-aware-uncertainty-FBD3.git` 等 | ❌ `fatal: repository ... not found`（exit 128，无 git 后端） |
| 页面重定向 | `HEAD /r/Structure-aware-uncertainty-FBD3/` | 302 → `/api/repo/<id>/file/` |
| 仓库内容 API | `GET /api/repo/<id>/file/` | ❌ `401 {"error":"not_connected"}`（前端文案 "You must be logged in to perform this action."） |
| zip/archive 路径 | `/r/<id>/archive/refs/heads/main.zip` 等 | ❌ 返回 SPA 外壳（非真实下载） |

结论：该 4open.science 仓库只对**已登录（GitHub OAuth）或持有 review-handoff
token（clientId + intentId + token）**的访问者开放，worker 无凭据、无法通过
任何公开路径取到源码。**故本目录「未能接入原复现包」**，按工单明示的降级路径
退而做**本地参考实现**（可注入接口 + 合成降级），无条件假设原复现包行为；下文的
算法细节均来自论文原文，逐项引式/节。

## 一、算法要点（对应论文，逐项引原文）

三阶段管线把逐 token 不确定度组织成「结构感知」表示，再做端-云 agentic 路由：
（见 `notes/2612.22031-Structure-Aware-Uncertainty.md` 全文精读笔记）

- **Stage ① token 级 Shannon 熵**（式 (1)）：`H_t = -Σ_v p_t(v) ln p_t(v)`，
  全词表、自然对数；解码时即可算，无需跑测试。
- **Stage ② 行级 upper-quantile 聚合**（式 (2)）：`H_{ℓ,metric} = metric(H_ℓ)`，
  metric ∈ {Line Mean, Median(P50), P75, P90, P95, Max}；每非空行一个摘要
  （含行尾 `\n` token），上分位（P75–P95）抗常规语法 token 稀释。
- **Stage ③ AST 结构维度**（式 (3)）：用 stdlib `ast` 把每非空行映射到
  **statement type**（Table I 11 类：Comment/Assignment/Conditional/Invocation/
  Iteration/Flow Transfer/Import/Definition/Exception/Context Management/
  Documentation + Other）、**nesting depth**（分箱 0/1/2/3/4+）、**reverse depth**
  `= depth_max - depth`（同上分箱）。行按 (type, depth, reverse depth) 归入
  **type-and-depth cell**。

**29 特征** = 8 全局（mean/std/min/median、`H>1`/`H>2` 占比、token 数、log token
数）+ 9 cell 分位（cell 内 Line P90 均值 → 该 cell 训练 CDF 分位，取 top-1/3/5/10
均值、整体均值/P75/P90、≥P90 占比、log cell 数）+ 12 轴向（Line P50/P90 先经
cell CDF 归一、cell 内平均，再沿 type/depth/rdepth 三轴取 mean/max；
2 分位 × 3 轴 × 2 摘要）。对应论文 §IV-C / Figure 6 / Table VIII。

**预测器**：per-model **Logistic Regression + Random Forest 取平均**（"Combined"，
§IV-C），输入 29 特征，输出风险分 [0,1]（LOBO 交叉基准，论文均值 ROC-AUC 0.7065）。

**agentic 路由**（RQ4/§IV-D）：① 只对**可解析的 Python 编辑 patch**打分，浏览/命令
等例行步骤留在本地；② **无监督特征对齐**——用少量**无标签**样本 patch 把 29 个
特征经分位数映射对齐到函数级分布；③ 阈值取对齐后风险的 **10%/25%/50%** 分位，
patch 风险 > 阈值 → 路由到云端 GLM-5.3，否则留本地。

## 二、输入输出契约（可注入接口）

| 论文/工单概念 | 本实现 | 说明 |
|---|---|---|
| 生成代码 + 逐 token 熵 | `ScoredProgram(source, line_entropies, label?)` | 每行一个熵列表（空行 `[]`） |
| token 流 → 行对齐 | `align_tokens_to_lines(source, tokens)` | 约定见源码 docstring |
| 行级记录 | `LineRecord`（type/depth/rdepth + 6 行度量） | `analyze()` 产物 |
| 29 特征 | `compute(records, tokens, cell_stats)` | `FEATURE_NAMES` 定序 |
| cell CDF 参考 | `CellStats` / `build_cell_stats` | 训练集拟合、打分时冻结 |
| 风险预测器 | `RiskPredictor` + `LogisticRisk`/`RandomForestRisk`/`CombinedRisk` | **可注入**：接 sklearn/官方模型只需实现 `fit`/`predict_risk` |
| 无监督对齐 + 阈值 | `Alignment` / `build_alignment` / `select_threshold` | RQ4 |
| 端/云指派 | `RoutingPolicy` / `RouteDecision`（endpoint ∈ {local, cloud}） | 不确定度量 → 端/云 |

```python
from structure_aware_uncertainty import (
    analyze, build_cell_stats, compute, all_tokens, CombinedRisk,
    make_function_programs, make_eval_patches, build_routing_policy,
)

# 1) 函数级训练：拟合 cell CDF + 训练 Combined 预测器
train = make_function_programs(seed=0, variants=10)
stats = build_cell_stats([analyze(p.source, p.line_entropies) for p in train])
X = [compute(analyze(p.source, p.line_entropies), all_tokens(p.line_entropies), stats) for p in train]
y = [0 if p.label else 1 for p in train]
predictor = CombinedRisk().fit(X, y)

# 2) 无标签 agent patch 做无监督对齐 + 选阈值
agent = make_agent_patches(seed=1, variants=5)
AX = [compute(analyze(p.source, p.line_entropies), all_tokens(p.line_entropies), stats) for p in agent]
policy = build_routing_policy(predictor, X, AX, fraction=0.25)   # 10%/25%/50%

# 3) 新 patch（只传 29 特征）→ 端/云指派
d = policy.route(compute(analyze(p.source, p.line_entropies), all_tokens(p.line_entropies), stats))
print(d.risk, d.endpoint)   # 0.99 cloud（高风险 → 云端 GLM-5.3）
```

## 三、质量 / 成本 / 延迟口径（逐字引原文）

口径判定与 `notes/2612.22031-Structure-Aware-Uncertainty.md`、`成本延迟口径辨析.md`
一致：

- **质量**（§III-B 原文）：*"A generated program is labeled correct if it passes
  every test case and incorrect if any assertion, runtime exception, or timeout
  occurs."*；RQ4 用 pass rate / Core Pass Rate / Strict Pass Rate 与
  *"Gap Recovery = (Routed−Local)/(Cloud−Local)"*。→ 质量 = **功能正确率（Pass Rate）**。
- **成本**（§IV-D2 原文）：*"Across both benchmarks, we measure cloud cost by the
  number of API calls and tokens."* → 成本实质 = **算力（云端 API 调用次数 + token
  量）**，**非货币**（全文 0 命中 $/dollar/USD/price）。**成本是否含延迟：否**。
- **延迟三选一**：**(C) 完全缺失·未定义**（全文 0 命中 latency/delay/RTT；质量-成本
  之外无第三轴）。

**帕累托维度**：质量（Pass Rate / Gap Recovery）× 成本（cloud calls / tokens）
**二维，无延迟维**。cost 在 RQ4 是「路由效率」指标而非显式优化目标（无质量-成本
权衡式）。

## 四、DeviceRouterBench 映射

| 接口 | 方向 | 说明 |
|---|---|---|
| 输入 | patch 的 29 特征（由本地 LLM 解码 logprobs 经管线算出） | 可注入：接真模型只在解码侧取 logprobs |
| 输出 | `RouteDecision{risk, endpoint ∈ {local, cloud}, routed}` | 端=本地 open-weight LLM；云=GLM-5.3 |
| 决策 | `risk > threshold → cloud`，阈值 = 对齐后风险 10%/25%/50% 分位 | §IV-D |
| 成本口径 | cloud-call share（路由占比）+ cloud input tokens（token 占比） | 算力口径、非货币 |
| 质量口径 | 路由/只云/只本地三档的 Pass Rate → Gap Recovery | §IV-D2 |
| 延迟 | **缺轴** | 论文未定义，bench 端需外部补测 |

## 五、依赖与安装

无第三方运行时依赖（仅标准库 `ast`/`tokenize`/`math`/`random`/`bisect` 等）。
需要 Python ≥ 3.9（`ast.Match` 等特性须 3.10+；≥3.10 可跑全量 demo，契约级代码
3.9+ 兼容）。可选 `pytest` 跑单测。

```bash
cd implementations/structure-aware-uncertainty
python -m pytest -q        # 42 个单测（离线、确定性）
python -m structure_aware_uncertainty    # 端到端 demo
```

demo 示例输出（固定种子可复现）：

```
Structure-Aware-Uncertainty 离线 demo（合成数据，确定性）
训练样本: 80  特征维度: 29  留出函数级 ROC-AUC: 0.8561
路由阈值（风险分位数）:
  风险预算  25%  -> 阈值 0.6771
  风险预算  10%  -> 阈值 0.7047
  风险预算  50%  -> 阈值 0.4296
评估 patch: 96
25% 预算下：路由到云 21/96（cloud-call share 0.219）
  token share（云端输入 token 占比）: 0.244
  路由精度（被路由者中确为 buggy 的占比）: 1.000
  召回 / Gap Recovery（buggy patch 被路由占比）: 0.438
```

## 六、复现性

所有随机性来自显式种子：`make_function_programs(seed=...)` 用同一 RNG 生成同一
份合成数据，`RandomForestRisk(seed=...)` 用同一 RNG 建树，Logistic 回归为确定性
全批量梯度下降；固定种子即完全可复现（单测 `test_features_are_deterministic_and_repeatable`、
`test_random_forest_is_reproducible_with_seed`、`test_demo_runs_and_is_deterministic` 覆盖）。

## 七、fidelity 边界（务必读，诚实标注）

本实现是论文的**结构复现 + 合成降级**，不是论文实验复跑，也**不是**复现包接入。
逐项对照，均为**显式降级、不伪造**：

| 论文成分 | 论文原实现 | 本实现离线替代 | 边界说明 |
|---|---|---|---|
| 复现包 | 匿名 4open.science（需登录/评审 token） | **未能接入**（见 §〇） | 无源码可核，算法按论文原文逐式实现 |
| token 熵 `H_t` | 真实 LLM 全词表 `p_t(v)` | `shannon_entropy`：stdlib 逐字实现式 (1) | 输入熵由调用方/合成提供，不伪造 logprobs |
| 行级聚合 / AST 映射 | 论文 §II | `analyze`：`ast`+`tokenize` 逐字实现式 (2)(3)、Table I | comment 深度取「最近前驱语句深度」启发式（注释不在 AST 中） |
| 29 特征 | 论文 §IV-C | `features.py` 逐项实现 | cell/轴向 CDF 用 ECDF（`P(X≤x)=rank/n`）；轴向「mean/max」按论文压缩表述的忠实解读实现 |
| 预测器 LR+RF | sklearn | `LogisticRisk`+`RandomForestRisk`（stdlib，Gini 树 + GD） | Combined=两者平均保留；**sklearn→stdlib 为有意 fidelity 降级、不回改**；不声称与 sklearn/scikit-learn 输出逐位一致 |
| 无监督对齐 | 论文 §IV-D | `align.py` 分位数映射逐字实现 | 边界分位跟随 ECDF（min 映射到近 min 而非恰 min） |
| 训练/评测数据 | 7 LLM × 3 benchmark × 16,735 程序 | `synthetic.py` 确定性合成（6 函数模板 × 正确/错误） | 熵与 label 均为合成；无真实 LLM / 真实 benchmark |
| 云端 LLM | GLM-5.3 | 无（仅 `endpoint="cloud"` 标记） | 不接真机、不付费 API |
| 质量/成本数值 | Table XII/XIII 实测 | demo 输出的 precision/recall/call share/token share | **与论文数值不可直接比较**，仅验证管线结构与路由语义 |
| 延迟 | 缺失（C） | 未实现独立延迟轴 | 如实反映「延迟未定义」，bench 端需外部补测 |

**因此：本实现产出的 ROC-AUC、precision、Gap Recovery 与论文报告数值不可直接比较**，
但「token 熵 → 行级 upper-quantile → AST(type×depth×rdepth) → 29 特征 → LR+RF
Combined → 无监督对齐 → 风险阈值 → 端/云指派」这一算法结构与工单的「可注入接口」
均按论文口径实现。**合成数据与「未能接入复现包」是本实现的两条明确降级，不声称
是论文复跑或复现包对接。**

## 八、目录结构

```
implementations/structure-aware-uncertainty/
├── pyproject.toml                    # 包 structure-aware-uncertainty；deps 无（仅标准库）
├── README.md                         # 本说明（含复现包尝试、fidelity 边界）
├── structure_aware_uncertainty/
│   ├── __init__.py                   # 公共 API
│   ├── __main__.py                   # python -m structure_aware_uncertainty
│   ├── util.py                       # quantile(类型7)/mean/pstdev/top-k 等
│   ├── taxonomy.py                   # Table I 语句类型 + depth/rdepth 分箱
│   ├── entropy.py                    # Stage ① 式(1) + token→行对齐
│   ├── structure.py                  # Stage ②③ 式(2)(3) + LineRecord/line_infos/analyze
│   ├── features.py                   # 29 特征 + CellStats/build_cell_stats
│   ├── predict.py                    # RiskPredictor + LR + RF + Combined + roc_auc
│   ├── align.py                      # RQ4 无监督分位数对齐 + 阈值
│   ├── router.py                     # 端/云指派（RoutingPolicy/RouteDecision）
│   ├── synthetic.py                  # 确定性合成数据（函数级 + agent patch）
│   └── offline.py                    # 端到端 demo（run_demo/main）
└── tests/
    ├── test_entropy.py / test_taxonomy.py / test_structure.py
    ├── test_features.py / test_predict.py
    └── test_align.py / test_router.py / test_synthetic.py
```

依赖仅标准库；可选 `pytest` 跑单测。