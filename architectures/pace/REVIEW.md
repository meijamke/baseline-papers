# PACE 架构审视 REVIEW.md（据论文 · 据代码）

> 本文件为 issue #86 组③「pace / rsi-router / delegent」的审视产出。PACE 已有 `plan.md`/`views.md`/`code-4plus1.md`（issue #71 定稿），本文件做两步：**(1)** 复核三份已有文档是否忠于论文/代码；**(2)** 逐项对照实现是否符合架构方案（结论/gap/证据 file:line/建议）。**只列 gap、不改代码。**

## 一、已有文档审视结论（issue #86 步骤 1、2）

| 文档 | 审视结论 |
|---|---|
| `plan.md`（据论文） | ✅ **忠于论文**。三级级联（L0 cache/L1 检索直返/L2 纯 LLM）+ 联合 filler 控制 + 波动感知缓存准入，与 notes §IV-C 及 §III-A/B/C/D/E/F/G 一致；「无离线拟合参数」「延迟为独立目标轴、成本为约束项（纯货币 $/token）」「延迟不与成本合并」均引原文，口径判定与 `notes/2609.10372-PACE.md`、`成本延迟口径辨析.md` 一致，**无编造**。 |
| `views.md`（据方案） | ✅ **分层正确**。系统上下文的 edge/cloud 划分、数据视角、关键决策、模块职责/依赖/扩展点均**据论文**（未混入代码）；「架构视图≠设计视图」「数据视角属 views 而非 4+1」边界符合 `architectures/README.md` 分层约定。 |
| `code-4plus1.md`（据代码） | ✅ **与代码一致**。逐条核对 `file:line`：`latency.py path_latency(26)/ptfr(40)/perceived_latency(45)/coverage(52)/constraints_satisfied(64)`；`load.py LoadMonitor(29)/observe_ttft(58)/observe_arrival(63)/load_index(78)`；`thresholds.py adaptive_thresholds(36)/SteadyStateGate(72)/ThresholdController(134)`；`filler.py Filler(27)/ConstantFiller(39)/FillerController(63)/launch(77)/budget(81)`；`cache.py LexicalVolatilityClassifier(35)/SemanticCache(50)`；`scores.py ScoreProvider(21)/HashingScoreProvider(35)`；`router.py PaceRouter(20)/route(34)/_cascade(93)/_select(101)`——**全部命中**，无错行、无编造。 |

## 二、实现是否符合架构方案

**结论：部分符合（结构复现，fidelity 见 `implementations/pace/README.md` 第三节）。**

### 符合项（算法/公式一致，逐条复核过代码）

| 论文成分 | 证据 | 判定 |
|---|---|---|
| 式(1) PTFR `t_emb+t_route+t_path` | `latency.py:40-42 ptfr = elapsed_s + t_path` | ✅ 一致 |
| 式(2) PL = `min(t_f,t_i)`（filler 显示时）否则 `t_i` | `latency.py:45-49 perceived_latency` | ✅ 一致 |
| 式(3) coverage | `latency.py:52-54 coverage` | ✅ 一致 |
| 式(4) 约束规划 `E[Q]≥Q0, E[C]≤C0` | `latency.py:64-66 constraints_satisfied` | ✅ 一致 |
| 式(5) TTFT EWMA（α=0.3，冷启动 1.5s） | `load.py:58-61 observe_ttft`；`load.py:35-36` | ✅ 一致 |
| 式(6) 负载指数 `λ=clip(0.7·z(TTFT̂)+0.3·z(r))` | `load.py:78-82 load_index` | ✅ 一致 |
| 式(7)/(8) 阈值仿射调制（cache∈[0.90,0.98]、direct∈[0.70,0.85]） | `thresholds.py:36-40 adaptive_thresholds`；`thresholds.py:28-33` | ✅ 一致 |
| 稳态门控（adaptive kill switch，60s 窗，hold=10） | `thresholds.py:72-131 SteadyStateGate` | ✅ 一致 |
| 式(9) filler 启动 `1[P(inst)≤0.7]`（N=32 窗，先验 0.3） | `filler.py:77-79 launch`；`filler.py:55-60` | ✅ 一致 |
| 式(10) 等待预算 `clip(β·TTFT̂−t_elapsed)`（β=0.8，[0.2,1.2]s） | `filler.py:81-84 budget` | ✅ 一致 |
| 式(11) 波动感知缓存准入（volatile TTL=3600s） | `cache.py:67-77 store`/`_expired`；`cache.py:56` | ✅ 一致 |
| 三级级联 + filler 投机启动/即时取消 | `router.py:93-98 _cascade`；`router.py:62-66`（先 launch 后 `shown = s and level is LLM`） | ✅ 一致 |
| 无拟合参数 | `router.py:4-5` docstring（*"no parameters are fitted offline"*） | ✅ 一致 |

### 降级项（fidelity 边界，README 第三节已标注）

| 论文 | 实现替代 | 证据 |
|---|---|---|
| 真实句子编码器/向量库/检索器 | `HashingScoreProvider`（bag-of-token 哈希 + 余弦，**无语义**） | `scores.py:35-62` |
| 在线 TTFT/到达率 | 合成时间序列（`random.Random(seed)`） | `data.py:55/71` |
| 真实 filler 小模型 | `ConstantFiller(0.4)`（论文 worked example 值） | `filler.py:39-50` |
| 真实 Q（LLM-judge）/ C（token 计数） | 不计算，仅保留 `constraints_satisfied` | `latency.py:64` |

### gap / 偏差 / 风险

1. **真实 Q/C 不计算**（式(4) 约束判定只留接口，`latency.py:64`）：端到端「质量-延迟-成本」三维 trade-off 无法当前实测，需 bench 侧注入真实值（README 第三节第 3 条）。
2. **波动分类器是领域特定正则**（`cache.py:22-39 LexicalVolatilityClassifier`）：`price/promotion/discount/...` 是汽车销售领域词典，跨域需换词典（README 第三节）。
3. **稳态门控 CV 统计量未在论文逐字定义**（`thresholds.py:52-60 cv_gaps`）：实现用「窗口内相邻到达间隔 CV」，论文仅描述为 window CV（README 已声明）。
4. **filler 首帧时间固定 0.4s**（`filler.py:46`）：论文 worked example 值，真实 filler 需注入 `Filler.first_frame_time`。

### 建议（本轮不改）

- 接真实 `ScoreProvider`（`scores.py:21`）/`Filler`（`filler.py:27`）即可还原打分与 filler 精度；Q/C 由 bench 注入后式(4) 约束判定即可闭环。
- 与 `IMPLEMENTATION_AUDIT.md` §5 结论一致：PACE 为忠实结构复现（Eq.1–11 逐字转写），但输入信号与模态模型全为合成替身，故「部分符合」。