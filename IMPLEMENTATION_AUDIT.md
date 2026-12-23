# IMPLEMENTATION_AUDIT.md — 5 个实现是否符合架构方案

> issue #71 第二部分：逐项审视 `implementations/<slug>/` 是否符合 `architectures/<slug>/`（据论文）的架构方案。
> **本轮只列 gap、不改代码。** 结论 = 符合 / 部分符合 / 不符合；每条给证据（`文件:行号/函数`）+ 建议。
> 测试实测（2026-12-22）：hybrid-llm 20 passed · hera 40 passed · babr 42 passed · consroute 18 passed · pace 33 passed。

## 总表

| 实现 | 结论 | 忠实部分（据论文） | 主要降级/缺失 |
|---|---|---|---|
| hybrid-llm | **部分符合** | 三种标签式(1)(2)(4)、`score>τ→small`、cost advantage 口径、BCE 训练 | DeBERTa→哈希 n-gram；BART score→词法代理；MixInstruct→合成语料 |
| hera | **部分符合** | 两阶段 IL+RL、ε 偏好式(10)、R̂/Ĉ 决策条件估计、BCE+IL 正则 | 500M→小规模 Transformer；hidden states→哈希回退；真机环境→合成 |
| babr | **部分符合** | dual Bellman、continuation ridge、CP 证书、两阶段边界搜索、widthcap | logistic C 固定（弃 CV）；分流比例改 fractions；合成标定集 |
| consroute | **部分符合** | MLP 一致性预测、K-means+elbow、`U=λ1Acc−λ2Lat−λ3Cost`、cost=激活参数×token | `h_T`/reranker 标签合成降级；在线增量 BO 已实现（fidelity：需窗口各 tier outcomes 注入） |
| pace | **部分符合** | 式(1)–(11) 逐字转写、三级级联、filler 投机+取消、稳态门控、无拟合参数 | 编码/相似度/TTFT/filler 合成替身；**真实 Q/C 未计算** |

> 五个实现均为「结构复现」（路由规则/训练管线/证书/启发式按论文实现），输入信号与模态模型用**可注入接口 + 合成数据**显式降级——符合工单约定（README 各 fidelity 表已诚实标注），**无伪造**。无一达到「完全符合」（真实 encoder/judge/环境/在线闭环均未接），也无一「不符合」（核心算法忠实）。

---

## 1. Hybrid-LLM（implementations/hybrid-llm）

**结论：部分符合。**

### 符合项（算法/公式一致）

| 论文成分 | 证据 | 判定 |
|---|---|---|
| 式(1) 确定标签 `1[q(S)≥q(L)]` | `labels.py:41 deterministic_labels` | ✅ 一致 |
| 式(2) 概率标签样本均值 | `labels.py:71 probabilistic_labels` | ✅ 一致 |
| 式(3) `y^trans(t)` + `t*` 网格搜索 | `labels.py:79 transformed_labels`、`labels.py:110 select_transform_threshold` | ✅ 一致 |
| 式(4) BCE 训练 | `router.py:54 fit`（全批量 BCE 梯度） | ✅ 一致 |
| 路由 `score > τ → small`（§4.5） | `routing.py:20-36 route` | ✅ 一致 |
| cost advantage = 路由到小模型占比（§2.3） | `routing.py:108 n_small/n` | ✅ 一致 |

### 降级项（fidelity 边界，README 第六节已标注）

| 论文 | 实现替代 | 证据 |
|---|---|---|
| DeBERTa-v3-large（§4.1） | `HashingNgramFeatures` 字符 n-gram 哈希 | `features.py:26` |
| BART score `q(z)`（§2.3） | `SyntheticQualityScorer` 词法代理 | `quality.py:45` |
| MixInstruct 训练数据 | `make_synthetic_data` | `synthetic.py:74` |

### gap / 偏差 / 风险

1. **概率标签退化**：`SyntheticQualityScorer.quality`（`quality.py:70`）是确定性函数，因此式(2) 的「多采样软标签」在默认路径下退化为确定标签；多采样语义只由 `labels.py:24-38` 的嵌套序列 API 支持、未被合成数据实际触发。→ 风险：`probabilistic_labels` 分支缺少端到端测试覆盖。
2. **式(3)/(4) 变换标签训练链路无端到端 demo/测试**：`select_transform_threshold`（`labels.py:110`）已实现，但 README demo（`README.md:46-51`）只用 `deterministic_labels`。→ 建议：补一条 `transformed_labels → select_transform_threshold → fit` 的端到端用例。
3. **训练方式为全批量 GD（`lr=0.5, epochs=300`）**（`router.py:59-60`）：论文未指定优化器，属实现选择，数值与论文不可比（README 第六节已声明）。

**建议**（本轮不改）：补概率标签/变换标签的端到端测试；接真实 `FeatureExtractor`/`QualityScorer` 即可还原精度（接口已就位，`features.py:16`、`quality.py:16`）。

---

## 2. Hera（implementations/hera）

**结论：部分符合。**

### 符合项

| 论文成分 | 证据 | 判定 |
|---|---|---|
| 式(4) `X_diff = {x | R(τ_c)−R(τ_d)>δ}` | `il.py:24 select_x_diff` | ✅ 一致 |
| 式(5) 一致性标签 `y_t=1−𝕀[a^e=a^c]` | `il.py:42 consistency_label` | ✅ 一致 |
| 式(6) BCE 冷启动 | `il.py:63 bce_loss_grad`、`train.py:30` | ✅ 一致 |
| 式(7) 温度缩放采样 | `rl.py:25 rollout_decisions` + `router.py:43 sample` | ✅ 一致 |
| 式(8)/(9) R̂(d;s)/Ĉ(d;s) 决策条件平均 | `rl.py:74 StateGroup.estimate` | ✅ 一致 |
| 式(10) ε 偏好三支路 | `rl.py:107 preference_label` | ✅ 一致 |
| 式(11) BCE + IL 正则 | `train.py`（`beta·‖φ−φ_IL‖²`） | ✅ 一致 |

### 降级项（README 第五节已标注）

| 论文 | 实现替代 | 证据 |
|---|---|---|
| 500M decoder-only Transformer | 缩小规模（`d_model=24, n_layers=2`） | `config.py:14 HeraConfig`、`model.py:21` |
| 输入 = 大模型轨迹编码（hidden states） | `DefaultStateEncoder` 哈希回退 | `encode.py:43` |
| ALFWorld/WebShop/AppWorld | `SyntheticEnvironment` 难度序列 | `environment.py:37` |
| 云 API 费用 $（Table 1） | 云调用次数 / `cost_per_call` | `types.py:19 Endpoint` |

### gap / 偏差 / 风险

1. **合成环境状态转移不依赖路由决策**（难度序列外生）：相对真实 agent 环境（状态随动作分支）是简化（README 第五节末）。→ 风险：RL 阶段的「决策-回报」因果在合成环境下不成立，仅演示算法可学习性。
2. **IL 用「动作正确性」代理「动作一致性」**（`il.py:42`、README）：云动作恒为正确动作，故「设备动作正确 ⟺ 一致」；真实环境不严格等价。
3. **缺失决策跳过偏好标签**（`rl.py:144-145`：`n1==0 or n0==0 → continue`）：论文未说明缺边处理，实现不做 0.0 填充（避免系统偏差），属有意选择、已声明。
4. **完全平局保守选设备**（`rl.py:129`）：论文未定义该边界，实现做了选择并声明。

**建议**：接真实 `StateEncoder`（`encode.py:18` 接口已就位）与真实环境后，第 1、2 条简化自动消除；规模参数可回填 `d_model/n_layers` 至 500M 级。

---

## 3. BABR（implementations/babr）

**结论：部分符合（5 个中 fidelity 最高）。**

### 符合项

| 论文成分 | 证据 | 判定 |
|---|---|---|
| dual Bellman `V_s=min(Q_commit,Q_defer,min_j[c_j+g_{s→j}])` | `bellman.py:32 train_dp`（`bellman.py:40-55`） | ✅ 一致 |
| continuation 只用当前路径特征 | `bellman.py:51`（ridge 拟合 `V[cs]`） | ✅ 一致 |
| commit/continue/defer 前向重放 | `bellman.py:59 simulate` | ✅ 一致 |
| Clopper–Pearson 单侧区间 | `certify.py:117 cp_upper`、`certify.py:125 cp_lower` | ✅ 一致 |
| 两阶段边界搜索（freeze 类 → select → cert once） | `dual.py:78 babr_generate`、`dual.py:125 babr_select` | ✅ 一致 |
| widthcap 证书感知准入 | `rules.py:83-85 admits` | ✅ 一致 |
| 成本 = A10 等值 GPU-seconds + `h=m·c_GPT` | `cost.py:39 cloud_call_gpu_seconds`、`cost.py:54 human_deferral_cost` | ✅ 一致 |

### 降级项（README 第四节已标注）

| 论文/官方 | 实现 | 证据 |
|---|---|---|
| sklearn/scipy/pandas 官方码 | 纯 numpy 重写（等价语义） | `models.py`、`certify.py`、`types.py:86 Frame` |
| logistic `C` 官方 CV 选 {0.01,0.1,1,10} | 固定 `C=1.0` | `models.py:34` |
| 官方固定 3000/3000/6000 分流 | 30/30/30/10 fractions | `router.py:43 DEFAULT_SPLIT` |
| MMLU/HotpotQA 真实数据 | 合成带噪标定集 | `synthetic.py:105` |

### gap / 偏差 / 风险

1. **logistic `C` 弃 CV**（`models.py:34` `C=1.0`）：官方用交叉验证选 `C`，实现为确定性固定值以避免 CV 种子敏感性（README 第四节第 2 条）。→ 建议：如需与官方数值对齐，回填 CV 逻辑。
2. **分流比例改 fractions**（`router.py:43`）：为离线小样本可跑；README 已声明「不影响两阶段算法本身」。
3. **合成标定集不代表真实 MMLU/HotpotQA 分布**（`synthetic.py`、README 第四节第 5 条）。→ 建议：真实校准时替换为 DeviceRouterBench 缓存输出 + 标签。

**说明**：BABR 所需输入（置信家族特征 + 正确性标签）均可在缓存模型输出上离线计算，**不涉及 hidden states/logprob/GPU 实时推理**，故无需降级伪造（README 第四节第 4 条）——这是其 fidelity 最高的原因。

---

## 4. ConsRoute（implementations/consroute）

**结论：部分符合。**

### 符合项

| 论文成分 | 证据 | 判定 |
|---|---|---|
| MLP `f_θ` 预测一致性 `Ŝ(x)`（式(7)/(8)） | `predictor.py:38 MLPConsistencyPredictor`（论文 Eq.8 = **MSE**；代码 `predictor.py:115` 实现为 **BCE**，偏离论文 Eq.8） | ⚠️ 偏离论文 Eq.8 |
| K-means + elbow 定 K | `cluster.py:19 kmeans`、`cluster.py:82 elbow_k` | ✅ 一致 |
| `U=λ1·Acc−λ2·Latency−λ3·Cost`（式(9)） | `objective.py:76 utility` | ✅ 一致 |
| cost = 激活参数 × 生成 token | `objective.py:84 cost_of` | ✅ 一致 |
| 三层路由语义（最便宜且预期一致） | `objective.py:89 route_tier` | ✅ 一致 |
| 贝叶斯优化阈值 | `thresholds.py:121 BayesianOptimizer` | ✅ 一致 |

### 降级项（README 第四节已标注）

| 论文 | 实现替代 | 证据 |
|---|---|---|
| DLM prefill `[EOS]` 隐状态 `h_T` | `HiddenStateRepresenter`（注入）/ `HashFeatureRepresenter`（回退） | `encoder.py:35` / `encoder.py:83` |
| Qwen3-Reranker-4B / DeepSeek-V3 一致性标签 | `TrainingSample.consistency` 注入（合成） | `types.py:83`、`simulator.py` |

### gap / 偏差 / 风险

1. **在线增量 BO 已实现**（论文式(10)/Algorithm 2 L.12–26）：`router.py` 新增 `refresh_thresholds(new_samples, window=None)`，批量新查询到达后对相关簇在滑窗上增量刷新阈值。fidelity 边界保留：真实在线仅观测被服务 tier 的结果，反事实效用需窗口各 tier outcomes 注入（`TrainingSample`），与离线 fit 同口径，未伪装完整在线闭环。见 PR #114。
2. **τ1/τ2 符号约定与论文对调**（`objective.py:89-108`）：论文 Algorithm 1 给了确切约束 τ1>τ2 与逐字分支 `Ŝ>τ1→DLM / Ŝ>τ2→ELM / else→CLM`；代码把 device 门限命名为 `tau2`、cloud 门限命名为 `tau1`（要求 `tau1 ≤ tau2`），边界从论文严格 `>` 改为 `>=`（README 第五节第 1 条已声明）。
3. **λ1/λ2/λ3 论文未给数值**，默认 `(1.0, 0.2, 0.2)`（`objective.py:28`）。
4. **elbow 用 Kneedle 风格**（`cluster.py:82`）：论文只说「elbow 定 K」，实现选「到首尾连线距离最大」判肘（README 第五节第 4 条）。

**建议**：为还原论文在线能力，可在 `ConsRouteRouter` 增加「批量新查询到达 → 相关簇增量 BO」入口；成本轴如需货币口径由 bench 侧换算（README 第四节）。

---

## 5. PACE（implementations/pace）

**结论：部分符合。**

### 符合项

| 论文成分 | 证据 | 判定 |
|---|---|---|
| 式(1) PTFR / 式(2) PL / 式(3) coverage / 式(4) 约束 | `latency.py:26/40/45/52/64` | ✅ 一致 |
| 式(5) TTFT EWMA + 式(6) 负载指数 | `load.py:58 observe_ttft`、`load.py:78 load_index` | ✅ 一致 |
| 式(7)/(8) 阈值仿射调制 | `thresholds.py:36 adaptive_thresholds` | ✅ 一致 |
| 稳态门控（adaptive kill switch） | `thresholds.py:72 SteadyStateGate` | ✅ 一致 |
| 式(9) filler 启动 + 式(10) 等待预算 | `filler.py:77 launch`、`filler.py:81 budget` | ✅ 一致 |
| 式(11) 波动感知缓存准入 | `cache.py:50 SemanticCache` | ✅ 一致 |
| 三级级联 + filler 投机启动/即时取消 | `router.py:93 _cascade`、`router.py:62-65` | ✅ 一致 |
| 无拟合参数 | `router.py:5-8` | ✅ 一致 |

### 降级项（README 第三节已标注）

| 论文 | 实现替代 | 证据 |
|---|---|---|
| 真实句子编码器/向量库/检索器 | `HashingScoreProvider`（bag-of-token 哈希+余弦） | `scores.py:35` |
| 在线 TTFT/到达率 | 合成时间序列（`random.Random(seed)`） | `data.py:55/71` |
| 真实 filler 小模型 | `ConstantFiller(0.4)`（论文 worked example） | `filler.py:39` |
| 真实 Q（LLM-judge）/ C（token 计数） | 不计算，仅保留 `constraints_satisfied` | `latency.py:64` |

### gap / 偏差 / 风险

1. **真实 Q/C 不计算**：式(4) 的质量/成本约束判定只留接口（`latency.py:64 constraints_satisfied`），需 bench 侧注入真实值（README 第三节第 3 条）。→ 风险：端到端「质量-延迟-成本」三维 trade-off 无法在当前实现中实测。
2. **波动分类器为领域特定正则**（`cache.py:35 LexicalVolatilityClassifier`）：是汽车销售领域的一种实例，跨域需换词典（README 第三节）。
3. **稳态门控 CV 统计量未在论文逐字定义**：实现用「窗口内相邻到达间隔 CV」（`thresholds.py:52-60 cv_gaps`），README 已声明「论文仅描述为 window CV」。
4. **filler 首帧时间固定 0.4s**（`filler.py:39`）：论文 worked example 值，真实 filler 需注入。

**建议**：接真实 `ScoreProvider`（`scores.py:21`）/`Filler`（`filler.py:27`）即可还原精度；Q/C 由 bench 注入后式(4) 约束判定即可闭环。

---

## 总风险与后续

- 五个实现共同依赖「**可注入接口 + 合成数据**」约定（`FeatureExtractor`/`QualityScorer`/`StateEncoder`/`QueryRepresenter`/`ScoreProvider` 等），接真实信号只需实现对应接口、路由/训练代码不变——这是工单明确要求的 fidelity 边界，非缺陷。
- 数值上：**均不可与论文报告的数值直接比较**（README 各自声明），只验证「路由决策结构 + 可复现性」。
- 进入 DeviceRouterBench 帕累托评测前需补：真实信号接入 + 延迟/成本换算（AGENTS.md 红线 4），口径参考 `BENCHMARKS.md`。
