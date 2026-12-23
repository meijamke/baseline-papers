# BABR REVIEW.md — 架构审视（论文侧 + 代码侧 + 实现符合度）

> 审视范围：`architectures/babr/plan.md` + `views.md`（据论文）、`code-4plus1.md`（据代码 `implementations/babr/`）。
> 结论汇总：**论文侧文档忠于论文（无编造）· 代码侧 4+1 视图与代码一致（file:line 全部核实）· 实现「部分符合」（本组 3 篇中 fidelity 最高）。**
> 数据来源：`notes/2612.02027-BABR.md`（论文精读）、`implementations/babr/`（代码，逐文件核实）。

## 1. 论文侧审视：plan.md / views.md 是否忠于论文

**结论：忠于论文，分层正确，无编造。**

| 核对项 | plan.md/views.md 表述 | 与 notes 对照 | 判定 |
|---|---|---|---|
| 决策单元 | per-step（commit/continue/defer） | notes「每步 commit/continue/defer-human」 | ✅ |
| 输入信号 | 置信家族特征 + 校准后 `p_s` | notes「置信家族特征 + 正确性标签」 | ✅ |
| 打分 | dual Bellman `V_s=min(Q_commit,Q_defer,min_j[c_j+g_{s→j}])` | notes「continuation-aware dual Bellman」 | ✅ |
| 目标/约束 | selective risk ≤α + coverage ≥κ 下最小化轨迹成本 | notes 一致 | ✅ |
| 质量口径 | exact match + selective risk 约束 | notes 引原文一致 | ✅ |
| 成本口径 | 轨迹成本 A10 等值 GPU-seconds；`h=m·c_GPT` | notes 一致（含 r_A10=$0.203） | ✅ |
| 延迟口径 | 论文未定义 | notes「延迟未定义」 | ✅ |
| 理论保证 | Theorem 1/2/3 结构分区/近最优/有限样本证书 | notes「三类理论保证」 | ✅ |

分层核查：`plan.md`=架构方案（据论文，§1.1–1.7 + 关键定义速查）；`views.md`=架构视图（系统上下文 Mermaid/分层/数据视角/关键决策/训练更新）+ 设计视图（模块职责/依赖方向/数据结构/扩展点）——符合 `architectures/README.md` 定稿分层，**未混写代码侧内容**（`views.md` 明确标注「不是据实现代码」）。

**发现的问题**：无。plan.md/views.md 所有具体数值与引用（`r_A10=$0.203`、`h=m·c_GPT, m∈{0.1,…,10}`、`GPU-hours`、Llama-3.2-3B/Qwen3-14B/Llama-3.3-70B、GPT-5.4）均能在 notes 中溯源，无超出笔记的具体化内容。

## 2. 代码侧审视：code-4plus1.md 是否与代码一致

**结论：一致。file:line 全部逐文件核实通过。**

| code-4plus1.md 引用 | 实际代码 | 判定 |
|---|---|---|
| `types.py` Endpoint(20)/Topology(35)/Query(50)/Step(65)/RouteDecision(73)/Frame(86)/TopoPolicy(136) | 逐行匹配 | ✅ |
| `bellman.py` train_dp(32)/simulate(59)/outcome_metrics(145) | 匹配 | ✅ |
| `dual.py` mu_on_boundary(29)/babr_generate(78)/babr_select(125) | 匹配 | ✅ |
| `certify.py` betai(73)/beta_ppf(85)/cp_upper(117)/cp_lower(125)/cp_certificate(133)/tune_delta_split(147) | 匹配 | ✅ |
| `rules.py` opt_stats(29)/admits(68)/select(94) | 匹配 | ✅ |
| `router.py` BABRRouter(93)/make_split(50)/fit(142)/route_many(178)/evaluate(216) | 匹配 | ✅ |
| `cost.py` cloud_call_gpu_seconds(39)/human_deferral_cost(54) | 匹配 | ✅ |
| `features.py` agree_col(33)/legal_feats(58)；`risk.py` fit_risk_predictors(19)/precompute_p(26)；`topology.py` reachable_states(48)/succ_by_cost(76)；`synthetic.py` make_calibration(105) | 全部匹配 | ✅ |

Mermaid 图与依赖方向（`risk→models`、`bellman→features`、`dual→certify/rules`）与代码 import 一致。开发视图「依赖仅 numpy」与 `README.md:24`、`pyproject`/`models.py` 纯 numpy 重写一致。

## 3. 实现是否符合架构方案（复核 IMPLEMENTATION_AUDIT.md §3）

**结论：部分符合（5 篇中 fidelity 最高）。**

### 符合项（已逐项复核，与 IMPLEMENTATION_AUDIT.md §3 一致）

| 论文成分 | 证据 | 判定 |
|---|---|---|
| dual Bellman `V_s=min(Q_commit,Q_defer,min_j[c_j+g_{s→j}])` | `bellman.py:40-55`（`Q_commit=μ(p_s−α)−ν`、`Q_defer=h`） | ✅ |
| continuation 只用当前路径特征 | `bellman.py:46-51`（`legal_feats(s)` ridge 拟合 `V[cs]`） | ✅ |
| commit/continue/defer 前向重放 | `bellman.py:59 simulate` | ✅ |
| Clopper–Pearson 单侧区间 | `certify.py:117`/`125`/`133` | ✅ |
| 两阶段边界搜索 | `dual.py:78 babr_generate` + `dual.py:125 babr_select`（动作向量 md5 去重 `dual.py:133`） | ✅ |
| widthcap 证书感知准入 | `rules.py:83-85 admits` | ✅ |
| 成本 = GPU-seconds + `h=m·c_GPT` | `cost.py:39 cloud_call_gpu_seconds` + `cost.py:54 human_deferral_cost` | ✅ |

### 降级项（README 第四节已标注，已复核）

| 论文/官方 | 实现 | 证据 |
|---|---|---|
| sklearn/scipy/pandas 官方码 | 纯 numpy 重写（等价语义） | `models.py`、`certify.py`、`types.py:86 Frame` |
| logistic `C` 官方 CV 选 {0.01,0.1,1,10} | 固定 `C=1.0` | `models.py:34`（`LogisticRegressor(C=1.0)` 无 CV 循环） |
| 官方固定 3000/3000/6000 分流 | 30/30/30/10 fractions | `router.py:43 DEFAULT_SPLIT` |
| MMLU/HotpotQA 真实数据 | 合成带噪标定集 | `synthetic.py:105 make_calibration` |

### gap / 偏差 / 风险（复核确认，无新增）

1. **logistic `C` 弃 CV**（`models.py:34`）：确定性固定值，避免 CV 种子敏感性（README 已声明）。→ 数值无法与官方对齐，需对齐时回填 CV。
2. **分流比例改 fractions**（`router.py:43`）：离线小样本可跑；不影响两阶段算法本身（README 已声明）。
3. **合成标定集不代表真实分布**（`synthetic.py`）：真实校准需替换为 DeviceRouterBench 缓存输出+标签。
4. **延迟缺失**（论文未定义，非 gap）：代码不建模延迟（`cost.py` 注释、README），与本组口径一致。

**建议**（本轮不改）：① 如需数值对齐，回填 logistic CV；② 真实校准用 DeviceRouterBench 缓存替换 `make_calibration`。BABR 所需输入（置信特征+正确性标签）均可离线缓存计算，**无需 hidden states/logprob 降级伪造**，故 fidelity 最高。

## 4. 修复记录

- **B1 回填**（据 `VERIFY.md` B1 终核结论）：将人工 deferral 成本倍率集合 `m` 由简写 `{0.1,…,10}` 回填为论文 Supplementary §S3.2 的 8 个离散值 `{0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 10}`。改动位置：`plan.md:40`、`notes/2612.02027-BABR.md:6`。