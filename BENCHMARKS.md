# BENCHMARKS：125 篇 notes 里的评测基准 / 数据集 / 路由评测协议（指导 DeviceRouterBench）

> 目的：把 `notes/` 125 篇里的**评测基准 / benchmark / 数据集 / 路由评测协议**整理成单一清单，给 DeviceRouterBench 提供**评测维度、指标、口径、数据**的直接依据。每篇的质量/成本/延迟口径均引 notes 原文（章节/式号），不猜不补；代码状态沿用 notes 诚实标注（未实测即标「待核实」）。
>
> 覆盖：18 篇。分三档——**A 直接评测基准**（有数据集+可复用指标）、**B 评测方法学/协议**（无固定数据集但定义评测口径）、**C 审计/门禁协议**（评测可信度/隐私/部署合规）。核心指标一览见文末 §4。

---

## 0. 结论速览（对 DeviceRouterBench 的指导）

1. **评测维度**：现成基准只覆盖「质量(正确率/acceptability)×成本($/token 或 GFLOPs/升级率)」二维；**延迟维度只有 RouterWorld 原生给出**（`latency(q,m)=TTFT_m+(N−1)×ITL_m`，Eq.1），其余基准延迟要么缺失、要么「并入成本」。DeviceRouterBench 若要做「质量-成本-延迟」三轴，**延迟口径必须取自 RouterWorld Eq.1，成本与延迟要像 Who-Pays 那样显式分离**。
2. **核心指标清单（可复用）**：AIQ（RouterBench/CodeRouteBench）、NDCH（RouterBench）、L-DCG / Acc@1-L（RouterWorld）、AvgAcc/Gain/Gap（LLMRouterBench）、RowPass/TrajPass/resolve rate（TwinRouterBench）、hypervolume（VidRouteBench，另见 PISA）、AUROC/AUPRC（Eval-Escalation）、headroom/gap closure（RouteabilityBench）、部署违约率（MARC）。
3. **口径纪律**：成本必须显式判「纯货币 $/token」vs「算力 GFLOPs」vs「升级率（计算量代理）」；延迟三选一「独立轴/并入成本/缺失」标注（AGENTS 红线 2/3）。**RouteabilityBench 的教训：报路由增益前，必须先报「路由可行性」（SBS headroom / tied-best / gap closure）**。
4. **数据差距（DeviceRouterBench 必须自己补）**：① 现成基准全是**云端模型池**，无真实端/边/云三层硬件拓扑；② 绝大多数基准**延迟缺失**；③ 只有 RouterWorld 给「质量×延迟、去货币成本」的端端口径。三者叠加 = DeviceRouterBench 的差异化空间。

---

## 1. A 档：直接评测基准（数据集 + 可复用指标）

### 1.1 RouterBench（2403.12031）— 路由评测奠基基准

- **年份/venue**：2024-03（v2 2024-03-28），预印本 cs.LG。
- **评测什么**：首个标准化多 LLM 路由评测框架。`405,467 samples, covering 11 models, 8 datasets, and 64 tasks`（§4.3）；MMLU/HellaSwag/GSM8K/ARC-Challenge/Winogrande（5-shot exact match）＋ MBPP/MT-Bench/RAG（0-shot，GPT-4 judge）。
- **质量怎么测**：`q_m = E[q(LLM_m(x)) | x∈D]`（§3.1）；Appendix A.4 `exact match … GPT-4 for answer evaluation … normalized to [0,1]`。
- **成本怎么测**：纯货币 $——`For all proprietary models, we calculate the cost of input and output results based on their API pricing. For open-source models, we utilize Together AI …`（§A.1）；`We approximate the total cost using the cost per token metric.`（§5.1）。
- **延迟**：**缺失·未定义**（§6 自认 `currently only focuses on performance and economic cost`）。
- **核心指标**：`NDCH`（non-decreasing convex hull，§3.2，即质量-成本帕累托前沿）；`AIQ(R_θ)=1/(c_max−c_min) ∫ q̃ dc`（§3.3，归一化前沿下面积）；`Oracle`（§4.4 上界）。
- **代码/数据**：官方 `withmartian/routerbench`（notes 标待核实；数据 405k 样本公开）。
- **对 DeviceRouterBench 可借鉴**：AIQ + NDCH 是「质量-成本前沿归一化面积」的**奠基口径**，DeviceRouterBench 应直接复用 AIQ 作统一质量-成本度量，再**叠加延迟轴**（AIQ 只积分成本维，需仿 RouterWorld 做 latency 加权版）。
- **差距**：无延迟轴；无端/边/云设备层。

### 1.2 RouterWorld（2610.26511）— 唯一原生「质量×延迟」端端口径基准

- **年份/venue**：2026-10，预印本（Amazon + HKU）。
- **评测什么**：latency-aware 路由基准。`371k 单轮响应 + 76k agentic 轨迹`（7 开源模型 2B–235B）；两个部分可观测 setup：Cold-Start（静态稀疏日志）与 Voyager（流式、路由决策塑造未来分布）；评 13 路由基线。
- **质量怎么测**：LLM-as-judge 二值正确性——`a standardized binary judgment (correct or incorrect) … via Claude-4.5-Sonnet`（§4.3）；指标 Acc@1、DCG（Eq.2）。
- **成本**：**无货币成本**——`we focus on latency-derived efficiency … rather than monetary cost`（§3.1）。
- **延迟怎么测（第一性效率轴）**：`latency(q,m) = TTFT_m + (N_{q,m} − 1)×ITL_m`（Eq.1，硬件实测 TTFT + 每 token 延迟）；latency-aware 指标 `L-DCG(q)=1[m*∈C_q]·(ℓ_min/ℓ_m*)·1/log2(r+1)`（Eq.3）与 Acc@1-L。
- **核心指标**：Acc@1、DCG、**L-DCG、Acc@1-L**（延迟加权 DCG/Acc）。
- **代码/数据**：摘要称 `Code and benchmark data are publicly available`（无正文 URL，标注待核实）。
- **对 DeviceRouterBench 可借鉴**：**DeviceRouterBench 端端「质量×延迟」口径的原生锚点**——延迟轴直接照搬 Eq.1（TTFT + (N−1)×ITL），L-DCG 作延迟感知指标。
- **差距**：候选全是同构云端开源模型池（无三层硬件），需自行补货币成本轴才能回到端边云 3D。

### 1.3 LLMRouterBench（2601.07206）— 大规模多模型统一基准

- **年份/venue**：2026-01，预印本（NWPU + 上海 AI Lab）。
- **评测什么**：`400K+ 实例、21 数据集、33 模型`（20 轻量开源 + 13 旗舰专有）；整合 10 个路由 baseline；性能导向 / 性能-成本权衡两范式。
- **质量怎么测**：准确率——`AvgAcc=(1/|D|)Σ Acc(a,d)`（Eq.11）；`Gain@b=(1/|D|)Σ(Acc(a,d)/Acc(b,d)−1)`（Eq.15）；`Gap@O=(1/|D|)Σ(1−Acc(a,d)/Acc(O,d))`（Eq.16）。
- **成本怎么测**：API 货币成本 $——`cost information collected from OpenRouter and official APIs`（§3.1/Table 8）；`CostSave=1−Cost(θ†)/Cost(B)`（Eq.30）、`ParetoDist`（Eq.43）。
- **延迟**：**近似独立第三轴、非正式指标**——`approximate end-to-end response time … indicative rather than definitive`（§4.2.2/Limitations）。
- **核心指标**：AvgAcc / Gain@b / Gap@O / CostSave / ParetoDist。
- **代码/数据**：✅ `ynulihao/LLMRouterBench`（未实测运行）。
- **对 DeviceRouterBench 可借鉴**：**Gain/Gap@Oracle 口径与多数据集多模型规模**是 DeviceRouterBench 的参照；其「token×OpenRouter 吞吐」的延迟估算可当延迟口径下限。
- **差距**：无端边云设备层；延迟仅估算非实测（比 RouterWorld 的硬件实测弱）。

### 1.4 TwinRouterBench（2605.18859）— step 级 agentic 路由基准

- **年份/venue**：2026-05（v5 2026-10），预印本（Gradient + 多高校）。
- **评测什么**：step 级 agentic LLM 路由。静态 track `970 个 router-visible prefix`（520 实例 × SWE-bench/BFCL/mtRAG/QMSum/PinchBench，标注「执行验证过的目标 tier」）；动态 track `full 500-case SWE-bench Verified`（报告锁定 100 实例 18 Astropy + 82 Django）。
- **质量怎么测**：下游任务成功——`t⋆_i=min{ t∈T : ∃ m∈M_t, V_i(m;x_i)=1 }`（Eq.31，「最便宜且能正确处理当前步」的 tier）；静态三指标 `RowPass/RowExact/TrajPass`；动态 `resolve rate (the official SWE-bench predicate)`（§3.5）。
- **成本怎么测**：token/API 货币——`Static scoring is deterministic arithmetic over tier labels, trajectory membership, and token costs`（§3.4）；四桶 `cache_read / cache_write / fresh input / output`（§5.1），`total_router_cost_usd`。
- **延迟**：**完全缺失·未定义**（全文零命中 latency）。
- **核心指标**：RowPass / RowExact / TrajPass / resolve rate + realized API spend + leaderboard bill。
- **代码/数据**：✅ `CommonstackAI/TwinRouterBench`（静态 JSONL + 评分代码 + 动态 harness）。
- **对 DeviceRouterBench 可借鉴**：**step 级路由 + 确定性算术打分（无在线 LLM-judge）+ prompt-cache 四桶成本建模**，是 DeviceRouterBench agent 多步口径与缓存成本建模的现成范本。
- **差距**：延迟完全缺失；静态 corpus 标签绑定固定模型池+价格快照。

### 1.5 CodeRouteBench（2612.10245）— 质量约束成本最优编码路由基准

- **年份/venue**：2026-12，预印本（sangfor）。
- **评测什么**：2000 条语义保真脱敏企业编码请求，1 强参考（Claude Opus 4.8）+ 5 低成本候选（DeepSeek V4-Flash/Pro、Qwen3-Coder、Kimi K2.5、GLM 5.1）；14 类 task rubric（人工校准 91.7% 一致、κ=0.807）；测 13 策略。
- **质量怎么测**：二值 acceptability `a_i∈{0,1}`——`judged acceptable (a_i=1) if it reaches reference quality on the key rubric dimensions, not if it reproduces the reference response`（§2.2）。
- **成本怎么测**：纯货币 $——`Per-token input/output prices … Per-request costs are recomputed from logged token counts`（§F.1）；目标「质量约束下最低成本模型」。
- **延迟**：**未定义**（§F.4 `precomputed cost and latency … are excluded`）。
- **核心指标**：**AIQ**（成本-质量前沿归一化面积 `∫₀¹ q̃(x)dx`）；89.2% 请求存在更便宜合格候选；最强路由省 46% 参考成本、AIQ 0.878。
- **代码/数据**：✅ `sangfor-ai-infra-research/CodeRouteBench`。
- **对 DeviceRouterBench 可借鉴**：AIQ 复用 + **「质量可替代性」二值判据 + rubric 人工校准 + 违约预算**；「选可替代参考模型的最低成本模型」即 DeviceRouterBench 成本最优的判据。
- **差距**：单次编码路由无延迟轴；编码场景（需另补通用任务）。

### 1.6 RouteabilityBench（2611.34825）— 路由可行性门禁（先审计 routeability 再路由）

- **年份/venue**：2026-11，**NeurIPS 2026**。
- **评测什么**：`4 benchmark × 66 LLM` 的「路由到底可不可能」审计。RAP 5 诊断：D1 SBS/VBS headroom `Δroute=VBS−SBS`、D2 tied-best 饱和、D3 embedding→performance 可预测性、D4 forced routing regret/gap closure、D5 selective routing。
- **质量怎么测**：routeability = 「benchmark–portfolio 组合里是否含足够可学习的特异性，让路由胜过 always-SBS」；指标 `chain_of_thought_correctness / ifeval_strict_accuracy / omni_math_accuracy`。
- **成本怎么测**：**参数规模代理**（Table A.16 `All costs are parameter-size proxies, not real API prices`）。
- **延迟**：未定义。
- **核心指标**：headroom `Δroute`、forced routing regret `r_i=max_k Y_{i,k}−Y_{i,π(i)}`、`gap closure=1−r̄/Δroute`。
- **代码/数据**：runnable claim-verification package（无 GitHub URL；明确不发布 embedding/cache/router 重训代码）。
- **对 DeviceRouterBench 可借鉴**：**核心纪律——报路由增益前必须先报 routeability 诊断**（SBS headroom / tied-best / gap closure），否则「收益集中在 portfolio 依赖」会自欺。
- **差距**：成本=参数代理、单轮 HELM 式 benchmark。

### 1.7 SkillEval（2610.28767）— 技能级能力画像评测框架

- **年份/venue**：2026-10，预印本（ETH Zurich / EPFL）。
- **评测什么**：认知诊断模型（NCDM）迁移到 LLM 评估；`3,811 个 LLM、9,523 个题目、36M 条现实响应`，五大 benchmark（MATH/BBH/GPQA/MuSR/IFEval）。
- **质量怎么测**：正确概率——`p(S_ij=1)=sigmoid(f(α_j(θ_i−d_j)⊙q_j))`（§2.3, Eq.1）；有效性 `item 级 AUC=81.73`、`benchmark 级 Pearson r=0.989`（§3.3）。
- **成本怎么测**：算力 GFLOPs——`inference cost, estimated as computation per query in billions of floating-point operations (GFLOPs)`（§4.1）。
- **延迟**：**未定义**（全文 latency/delay/TTFT 零命中）。
- **核心指标**：item AUC / benchmark Pearson / cost–accuracy trade-off；`cheapest capable model` 阈值路由（§4.1）。
- **代码/数据**：`berkearda/skilleval`（notes 未核实）。
- **对 DeviceRouterBench 可借鉴**：「cheapest capable」阈值路由 + CAT 少样本拟合能力画像，可作 DeviceRouterBench 的**能力画像预计算**。
- **差距**：GFLOPs↔延迟无映射、仅 5 英文 benchmark，无端边云拓扑。

### 1.8 AgentOrch（2610.33375）— 企业工作流编排 benchmark

- **年份/venue**：2026-10，预印本（UNC + Workato）。
- **评测什么**：`650 SOP + 3,220 runtime variants + 64 工具接口`，对比 Global（一次生成完整工作流）vs Step-by-Step（ReAct 逐步）两种编排协议。
- **质量怎么测**：`Orchestration Accuracy = average of Execution Trace Accuracy and Side-Effect Accuracy`（§3.3）。
- **成本怎么测**：**推理开销代理**（`# LLM calls + # completion tokens`，无 $/FLOPs）；Step-by-Step 比 Global 多 `23.2× LLM calls、3.64× tokens`（§1）。
- **延迟**：未定义（仅 §A.2 `service-dependent latency`）。
- **核心指标**：Orchestration Accuracy / Final Accuracy / LLM calls / completion tokens。
- **代码/数据**：`github.com/workato-devs/AgentOrch`（未实测）。
- **对 DeviceRouterBench 可借鉴**：编排协议对比 + 执行开销代理口径。
- **差距**：非模型路由、无货币/延迟口径。

### 1.9 VidRouteBench（2611.28099）— 预算视频生成路由基准（非 LLM）

- **年份/venue**：2026-11，预印本（NTU + Baidu）。
- **评测什么**：16 个 arm（7 开源 text-to-video 家族 × 采样配置/分辨率）、27,110 clips，成本跨度 121×（$0.0025–$0.298/clip）。
- **质量怎么测**：9 维质量目标（VideoReward VQ/MQ/TA + SigLIP2 对齐/时序/低层统计），Bradley-Terry 校准 `68.7%`（§3）。
- **成本怎么测**：货币 $/clip——`wall-clock GPU-seconds … times $1.5 per GPU-hour`（§A）。
- **延迟**：**完全缺失**。
- **核心指标**：**hypervolume**（215 个 utility 方向）；OPMU 冷启动（K probe 估新 arm 质量）。
- **代码/数据**：✅ `dayuwang401/VidRouteBench`。
- **对 DeviceRouterBench 可借鉴**：「臂 = 模型 × 采样配置」的抽象 + OPMU 冷启动 + hypervolume 多目标度量（**注意：视频生成、非 LLM，mutatis mutandis**）。
- **差距**：无延迟、领域非 LLM。

---

## 2. B 档：评测方法学 / 协议（定义评测口径，无固定数据集）

### 2.1 Dynamic-Routers（2610.02762）— 商业路由器审计 + 分层指标

- **年份/venue**：2026-10，预印本（Fastino）。
- **评测什么**：6 商业路由器（OpenRouter/Azure/vLLM/Not Diamond/Nadir/Orca）× 8 任务 × 14 设置审计。
- **质量**：`y_ij ∈ {0,1} whether the model answers correctly`（§3）。
- **成本**：纯货币 $/query（`realized generation costs`，§5）。
- **延迟**：缺失。
- **核心指标**：cost–accuracy Pareto；revised `hard-band escalation rate / easy-band accuracy / easy-band cost`。
- **代码**：无公开。
- **可借鉴**：**发现商业路由器打不过「两个好模型随机路由」→ 评测必须用 hard/easy band 分层指标 + 好 SBS 对照**。
- **差距**：无延迟。

### 2.2 Eval-Escalation（2610.07354）— 升级信号评估方法论（5 种自欺）

- **年份/venue**：2026-10，预印本（Cisco）。
- **评测什么**：两级级联 SLM→LLM 升级信号（semantic entropy，式(1)）的评估方法论。
- **质量**：二值 `correct_small/correct_large`；三目标 needs_escalation / untrustworthy / large_success（Eq.2–4）；**AUROC/AUPRC**（§4）。
- **成本**：算力归一化——`cost(r)=1+ρ·r`（Eq.5）、`cost_router=k+rγ`（Eq.6）。
- **延迟**：未定义。
- **核心指标**：AUROC/AUPRC / routed accuracy / harmful（Eq.8）/ wasted（Eq.9）。
- **代码**：无公开链接。
- **可借鉴**：**五大自欺（困难度基线、oracle-headroom 前置检查、k 次采样固定开销使路由比 always-large 更贵——Eq.6/7）**是 DeviceRouterBench 每评一个路由信号都要过的自检。
- **差距**：单小/大模型对、无延迟。

### 2.3 Who-Pays（2610.23249）— 升级率成本 + 延迟/能耗独立实测

- **年份/venue**：2026-10，预印本。
- **评测什么**：置信度小→大级联路由，跨任务跨语言（Belebele/MMLU-ProX-Lite/SIB-200，英/孟/印/乌四语）。
- **质量**：`accuracy A(r)=(1/N)Σ a_i(r_i)`（Eq.7）。
- **成本**：**升级率 ρ 作计算量代理**——`we use escalation rate, rather than measured wall-clock latency, as the principal cost axis`（§3.4）；另附 GPU Wh/hours 实测。
- **延迟**：**独立实测轴（A）**——`L_i^π`（Eq.19）、`T_π`（Eq.20）、`Q_π`（Eq.21）+ P50/P95，且**不并入成本、不进决策目标**。
- **核心指标**：accuracy × 升级率 ρ；延迟/能耗独立列报。
- **代码**：✅ `sabbir5622r/multilingual-llm-routing`（待核实）。
- **可借鉴**：**「成本与延迟显式分离」的正确样例**——DeviceRouterBench 应照此把「升级率/成本」与「wall-clock 延迟」分开、不混入决策。
- **差距**：升级率非 FLOPs/货币；离线配对预测非在线级联。

### 2.4 Pyramid-MoA（2602.19509）— 级联的回顾性实证审计

- **年份/venue**：2026-02（v4 2026-12），预印本。
- **评测什么**：小模型集（3 小模型 + XGBoost selector）→强模型（Llama-3.3-70B）两级级联的回顾性审计（GSM8K/MMLU/MBPP）。
- **质量**：accuracy，`G_j=Y_{strong,j}−Y_{incumbent,j}∈{−1,0,1}`（Eq.3）；GSM8K/MBPP 精确匹配/单元测试。
- **成本**：纯货币 $/token（Appendix B.3；`latency … are excluded`）。
- **延迟**：未定义（§5 future work `response time/deadline`）。
- **核心指标**：accuracy vs escalation cost；selector AUROC/Brier。
- **代码**：无。
- **可借鉴**：**同强模型调用数 vs 同成本两种口径对照 + panel-informed gate**。
- **差距**：无延迟、纯云端。

---

## 3. C 档：审计 / 门禁协议（评测可信度 / 隐私 / 部署合规）

### 3.1 RouteabilityBench 门禁 —— 见 §1.6（同属 A 档，兼作门禁）

### 3.2 MARC（2611.20417）— 部署承诺审计

- **年份/venue**：2026-11，预印本。
- **评测什么**：对已构造 cost-aware router 的部署承诺审计（MARC-P bootstrap / MARC-S 共享重采样）。最便宜可部署路由部署率 91.82% 但 32.22% 违约 → MARC-P 降到 0.73%。
- **质量**：选择性风险 `R(π)=E[A_π ℓ_π]/E[A_π]`（Eq.1）+ 覆盖率约束（`R≤r⋆, C≥c⋆`）。
- **成本**：服务成本 $/query（benchmark trace）。
- **延迟**：缺失（`cannot assign a monetary value to … delays`）。
- **核心指标**：部署率 / 违约率 / conditional violation。
- **可借鉴**：**DeviceRouterBench 部署可信度维度**——「最便宜可行路由是否真遵守部署承诺」要在选型后审计。
- **差距**：无延迟。

### 3.3 CascadeLedger（2610.20668）— 级联账本审计框架

- **年份/venue**：2026-12（v3），预印本 cs.CR。
- **评测什么**：级联推理的账本式审计（call-before-read、CPNI、CIF、PPAM）。
- **质量**：task accuracy `m_task`（归一化答案匹配，§3.6）。
- **成本**：复合——`Declared cost c_decl sums the protocol's resource units and accounting time`（§3.5）。
- **延迟**：**并入成本（B）**——`Declared latency component`（accounting ms）；实测 serving latency 未测（§D.1）。
- **核心指标**：m_task / m_proxy / paid calls / ledger units。
- **可借鉴**：信息/资源完整性审计口径；**注意其「延迟」是声明式账务时间、非实测**。
- **差距**：无货币成本。

### 3.4 Routing-Meta-Leak（2610.09981）— 路由元数据隐私审计

- **年份/venue**：2026-10，预印本 cs.CR。
- **评测什么**：路由决策元数据隐私泄露（WildChat-1M/LMSYS-Chat-1M + RouterBench；RouteLLM/notdiamond/vLLM Semantic Router）。
- **质量**：`Acc(R)=(1/N)Σ[R_i a^S_i+(1−R_i)a^W_i]`（Eq.8）。
- **成本**：纯货币 $/request（RouterBench 2023–24 价）。
- **延迟**：**out of scope**（§III-E `Latency and timing channels are out of scope`）。
- **核心指标**：强模型率差 `Δ_adj`、per-request 隐私损失 `ε`、`ΔAUC`、user-level AUC。
- **可借鉴**：DeviceRouterBench 的隐私/元数据审计维度。
- **差距**：成本历史价、延迟排除。

### 3.5 Audit-Escalation（2610.21270）— 升级误诊审计（医疗）

- **年份/venue**：2026-10，预印本。
- **评测什么**：400 合成医疗工作流 episode（40 语义种子 × 2 参数化 × 5 扰动），4 类任务。
- **质量**：decision accuracy + escalation sensitivity/specificity + missed-escalation rate。
- **成本**：误分类代价 `u_TP=u_TN=1, c_FP=1, c_FN=5`（5:1，§III-C）。
- **延迟**：缺失（trace 日志顺带）。
- **核心指标**：missed-escalation rate（32–97% → 0.12–0.24）。
- **可借鉴**：「该升级不升级」的审计口径（DeviceRouterBench 升级决策的对错判定）。
- **差距**：医疗、5:1 代价非货币。

### 3.6 RouteLeak / Contention-Leakage（2612.23842）— cache-aware 路由时序侧信道审计

- **年份/venue**：2026-12，预印本 cs.CR（USC）。
- **评测什么**：5 个开源 cache-aware router（sglang-router/vllm-router/SMG/AIBrix/Ray Serve）的租户隔离时序侧信道。
- **质量/成本**：**均未定义**（无质量/成本轴）。
- **延迟**：侧信道观测信号（非路由帕累托轴；median latency +92ms Shared/+1ms Fresh）。
- **核心指标**：AUC / identification accuracy / median latency shift。
- **可借鉴**：cache-aware 路由的租户隔离审计（DeviceRouterBench 若做多租户/缓存复用，需防时序泄露）。
- **差距**：安全审计、无质量-成本-延迟帕累托。

---

## 4. 核心指标与口径速查（DeviceRouterBench 直接取用）

| 指标 | 出处 | 定义要点 | DeviceRouterBench 用法 |
|---|---|---|---|
| **AIQ** | RouterBench §3.3 / CodeRouteBench | 质量-成本归一化前沿下面积 | 统一「质量-成本」度量，再叠加延迟 |
| **NDCH** | RouterBench §3.2 | 非递减凸包（质量-成本帕累托前沿） | 画前沿 |
| **L-DCG / Acc@1-L** | RouterWorld Eq.3 | 延迟加权 DCG/Acc，`ℓ_min/ℓ_m*` | **延迟感知指标（端端口径默认）** |
| **latency(q,m)=TTFT+(N−1)×ITL** | RouterWorld Eq.1 | 硬件实测延迟 | **延迟轴唯一定义（照搬）** |
| **AvgAcc / Gain@b / Gap@O** | LLMRouterBench Eq.11/15/16 | 相对 best/Oracle 的增益与差距 | 算法对照基准 |
| **RowPass / TrajPass / resolve rate** | TwinRouterBench §3.2/3.5 | step 级/轨迹级通过率 | agent 多步口径 |
| **hypervolume** | VidRouteBench §7（另 PISA） | 多目标支配体积 | 多目标前沿面积 |
| **AUROC / AUPRC** | Eval-Escalation §4 | 升级信号排序质量 | 路由信号评估 |
| **headroom / gap closure** | RouteabilityBench | `Δroute=VBS−SBS`、`1−r̄/Δroute` | **路由可行性门禁（必报）** |
| **违约率 / conditional violation** | MARC | 部署承诺违反比例 | 部署可信度 |

**成本口径（红线 2）**：三选一显式标注——纯货币 $/token（RouterBench/LLMRouterBench/TwinRouterBench/CodeRouteBench/Pyramid-MoA）、算力 GFLOPs（SkillEval）或归一化计算量/升级率（Eval-Escalation/Who-Pays/AgentOrch）、误分类代价/声明单位（Audit-Escalation/CascadeLedger）。**延迟三选一（红线 3）**：独立轴（RouterWorld/Who-Pays）、并入成本（CascadeLedger）、缺失（其余绝大多数）。

---

## 5. 本文件边界

- 只整理 `notes/` 125 篇内的评测/审计/协议类；**路由算法类（端边云 12 篇等）在 `审视与选型修订.md` §3.4，不在本文件**。
- 代码/数据可得性沿用 notes 诚实标注：未实际访问安装即标「待核实/未实测」，不判「能跑」。
- 口径均引 notes 原文章节/式号，复核见 `INDEX.md`、`成本延迟口径辨析.md`。