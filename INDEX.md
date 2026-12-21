# 分类主清单（端边云 / 端端 / agent多步 / 理论 / 工业 / 系统 / 审计）

> 覆盖 `notes/` 全部 **125 篇**精读笔记。每篇的**质量/成本/延迟定义**均来自全文精读（引原文），详见 `notes/`。⚠️=降级（非模型级路由，或纯云端多模型路由/网关，仅广义参考）。「延迟」一列能一眼看出文献缺口；**latency-aware 文献（RouterWorld/PACE/Timeout-Cascades 等）的延迟是「目标轴/独立轴」而非成本成分**，口径表中如实标注。分类口径与「成本是否含延迟」逐字复核见 `成本延迟口径辨析.md`。

## 一、端边云模型/服务路由（真实设备/边缘/云端拓扑的模型级/级联路由，最贴近 edge-router）

| 论文 | 日期·会议 | 质量定义 | 成本定义 | 延迟定义 | 帕累托 | 代码 | 笔记 |
|---|---|---|---|---|---|---|---|
| **Hera** (2605.24598) | 05-23 · 预印本 | 任务成功率（0/1，%）"average task success rate" | 两层：RL=云调用次数；评测=云 API 费用 $（Table 1 "Cost (10⁻³ $)"） | 端到端轨迹延迟(秒,墙钟) Table "Time (s)"，**仅报告不进目标**；§6.2 说 "cost includes … latency" 措辞含糊 | 质量-成本 2D（延迟仅报告）· 端边云 step 级 | 无 | [notes](notes/2605.24598-Hera.md) |
| **ConsRoute** (2603.21237) | 03-22 · 预印本 | Acc="average correctness of responses"（exact match / LLM judge） | "activated model parameters × generated tokens"（**计算量，非$**） | "end-to-end latency, includes computation time and communication delays"（ms） | **质量-成本-延迟 3D** · 端边云三层 | 无 | [notes](notes/2603.21237-ConsRoute.md) |
| **Pro-Router** (2608.28726) | 08-28 · AAAI'27 | AUROC / shipping-acc / PGR | **未定义货币成本**（仅算力/吞吐/资源占用） | 路由信号 2–3ms + serving ms + 吞吐(req/s) + RTT 鲁棒 | 质量-延迟-吞吐（**成本轴缺位**）· 边缘-云两层(多模态) | ✅可跑 | [notes](notes/2608.28726-Pro-Router.md) |
| **HybridInfer** (2609.30270) | 07-14 · 预印本 | BERTScore-F1（语义相似度） | USD/query（cloud 0.0053） | 总延迟 ms + TTFT（奖励含 w_l·ℓ 项） | **质量-成本-延迟 3D**（样本极小、代码 404） | 404 | [notes](notes/2609.30270-HybridInfer.md) |
| **BABR** (2612.02027) | 12-01 · AAAI'27 | 正确率（MMLU exact / HotpotQA normalized EM，二值） | 轨迹成本=累计模型调用 + 人工 deferral（A10 等值 GPU-seconds，云端 $ 换算） | 缺失（仅 intro 一句） | 轨迹成本-自动化覆盖率 · 端边云级联(本地+云+人工) | ✅官方 | [notes](notes/2612.02027-BABR.md) |
| **Hybrid-LLM** (2404.14618) | 04-22 · ICLR'24 | BART score q(z)；quality gap H(x)=q(S(x))−q(L(x)) | cost advantage=路由到小模型的查询占比（**无量纲代理，非货币**） | 缺失（§4.4 router latency 仅证开销可忽略） | 质量-成本 2D · edge-cloud 路由（延迟缺） | 无 | [notes](notes/2404.14618-Hybrid-LLM.md) |
| **Self-REF** (2410.13284) | 10-17 · 预印本(v3 2025-06) | accuracy（预测正确性 ŷ=y，无显式公式） | **复合："GPU hours and latency"（含延迟）** | **并入成本**；per-token latency 又单报 | 质量-成本(延迟并入) 2D · 端边云结构，可退化端端 | 无 | [notes](notes/2410.13284-Self-REF.md) |
| **RSI-Router** (2609.34712) | 09-28 · 预印本 | 成功率 % / reward（WebShop 0–1） | USD（官方价 + 小模型 1:30） | 未定义 | 质量-成本 2D（端边云两档）· subtask 级进化路由 | 无 | [notes](notes/2609.34712-RSI-Router.md) |
| **PACE** (2609.10372) | 09-10 · 预印本 | LLM-as-judge 答案质量 + cache error rate + filler–answer conflict rate | **纯货币 $/token**（API token cost，式 (4) 约束项） | **(A) 独立轴且为主目标**：PTFR 感知延迟（Eq.1）最小化，PL（Eq.2） | **质量×延迟(目标)×成本(约束) 3D** · 端边云级联服务路由 | 无 | [notes](notes/2609.10372-PACE.md) |
| **Feasibility-Condition** (2611.05394) | 11-04 · 预印本 | 质量权衡曲面（position paper，未实测） | 抽象边际成本 κ（binding currency：money/energy/throughput，**§10.1 明言折叠延迟**） | **(B) 并入成本**（非独立轴） | 质量×成本（延迟内折）· 端边云三层理论 | 无 | [notes](notes/2611.05394-Feasibility-Condition.md) |
| **Delegent** (2611.33098) | 11-24 · 预印本 | 任务成功率（编码=隐藏测试通过；搜索=LLM-as-judge 判分） | 纯货币 $/token（frontier API 计费，含 prompt caching） | (A) 独立报告：wall-clock/任务（delegation 约慢 2×） | 质量-成本 2D · 端-云多智能体 harness（本地 SLM + 云端 frontier，subtask 级角色路由） | ✅官方 | [notes](notes/2611.33098-Delegent.md) |
| **Structure-Aware-Uncertainty** (2612.22031) | 12-14 · 预印本 | 功能正确率（通过全部测试/Pass Rate） | 算力（cloud API calls + tokens，非货币） | (C) 缺失（全文 0 命中 latency） | 质量-成本(cloud calls/tokens) 2D · 端-云 coding-agent 路由（本地 LLM + 云端 GLM-5.3） | ✅复现包 | [notes](notes/2612.22031-Structure-Aware-Uncertainty.md) |

## 二、端端（质量-延迟）

> 端端=质量-延迟，是「质量-延迟-成本」的真子集。**RouterWorld 是首个直接给出「质量×延迟」显式 2D、且无货币成本轴的原生端端口径基准**；ConsRoute / HybridInfer / PACE / MSAO 等端边云 3D 纸去掉成本轴可退化出端端 2D，但非原生端端产品。

| 论文 | 日期·会议 | 质量定义 | 成本定义 | 延迟定义 | 帕累托 | 代码 | 笔记 |
|---|---|---|---|---|---|---|---|
| **RouterWorld** (2610.26511) | 10-19 · 预印本(Amazon/HKU) | LLM-as-judge 二值正确性（Claude-4.5-Sonnet）；Acc@1、DCG（Eq.2） | **无货币成本**（§3.1 "focus on latency-derived efficiency … rather than monetary cost"） | **(A) 独立轴且为第一性效率轴**：latency(q,m)=TTFT_m+(N_q,m−1)×ITL_m（Eq.1）；L-DCG（Eq.3） | **质量×延迟 2D**（端端口径原生，L-DCG/Acc@1-L） | 待核实 | [notes](notes/2610.26511-RouterWorld.md) |

## 三、Agent 多步路由（step/任务级，多为质量-成本）

| 论文 | 日期·会议 | 质量定义 | 成本定义 | 延迟定义 | 帕累托 | 代码 | 笔记 |
|---|---|---|---|---|---|---|---|
| **ProgRouter** (2608.25992) | 08-26 · EMNLP'26 Findings | P(w)="Final task outcome"（pass rate/citation） | **GPU 能耗 E(m_t)（焦耳 J）** | 执行时间 Γ(m_t)（s，作约束/惩罚） | 质量-能耗-时间（约束式 3D） | 无 | [notes](notes/2608.25992-ProgRouter.md) |
| **GraphPlanner** (2604.23626) | 04-26 · ICLR'26 | task utility（acc/pass@1/CEM） | 货币 token×单价 $（Table 10 + compute_cost()） | 未定义 | 质量-成本 2D | ✅(需NIM key) | [notes](notes/2604.23626-GraphPlanner.md) |
| **RouteWeaver** (2610.19705) | 10-14 · 预印本 | r_task∈{1,0,−1}→accuracy | 货币 token×固定参考价 $（排除 router 自身） | 未定义 | 质量-成本 2D（模式选择+step 级） | ✅官方 | [notes](notes/2610.19705-RouteWeaver.md) |
| **RIVET** (2610.23239) | 10-16 · 预印本 | 任务成功（二值 y∈{0,1}）/ accuracy+EM | API token 价格 $ | 未定义 | 质量-成本 2D | 无 | [notes](notes/2610.23239-RIVET.md) |
| **Handoff Curves** (2610.15993) | 10-11 · 预印本 | 二值任务成功 Y∈{0,1} | 账单 $（provider bills） | 未定义（step=回合索引） | 质量-成本 2D（至多一次 handoff） | 无 | [notes](notes/2610.15993-Handoff-Curves.md) |
| **CERA-MoA** (2609.18779) | 09-16 · 预印本 | r_base∈[0,1]（判等/通过率） | **无货币成本**（效率=Avg.Tokens+激活 agent 数） | 仅路由开销 11.87ms（无端到端） | 质量-效率 2D | 无 | [notes](notes/2609.18779-CERA-MoA.md) |
| **Relay-Router** (2612.10269) | 12-07 · 预印本 | 任务 pass rate（Pass(ξ)，二值） | 货币 $/token（prefix-cache 四档计费） | 缺失（TTL 是计费机制非延迟轴） | 质量-成本 2D（云端 agentic 多轮强/弱路由） | 无 | [notes](notes/2612.10269-Relay-Router.md) |
| **BudgetMem** (2602.06025) | 02-05 · 预印本 | F1 / Judge（记忆抽取质量） | **纯货币 $/token**（token→API 定价，式 8–9） | (A) 独立报告（本地受控部署，仅比 pipeline overhead） | 质量-成本 2D（agent-memory 预算档路由） | ✅官方 | [notes](notes/2602.06025-BudgetMem.md) |
| **R2V** (2605.16604) | 05-12 · 预印本 | SR（成功率） | 抽象价格常数（c_SLM<c_LLM，实验用 LLM 调用比） | 缺失 | 质量-成本(LLM 调用比) · 步级 SLM→LLM 升级 | 待核实 | [notes](notes/2605.16604-R2V.md) |
| **SynAct** (2610.12651) | 10-10 · 预印本 | final pass@1（正确性） | 专家/agent token 预算（分计，未折$） | 缺失 | 质量-成本(专家 token) 2D · 决策级专家分配 | 无 | [notes](notes/2610.12651-SynAct.md) |
| **EvoRouter** (2610.35690) | 10-21 · 预印本 | success@N | 算力（FLOPs） | 缺失 | 质量-算力 2D · 多智能体配置路由 | 无 | [notes](notes/2610.35690-EvoRouter.md) |
| **Partial-Routing** (2611.33402) | 11-24 · 预印本 | subtask 级 LLM-judge 质量分（0–10→/10）+ task 分数 | 纯货币 $/token（list price） | (C) 缺失（wall-clock 仅定性） | 质量-成本 2D · agent 内 subtask 级 delegation（云端双模型，不训练） | 无 | [notes](notes/2611.33402-Partial-Routing.md) |
| **MASA** (2611.40631) | 11-30 · 预印本 | pass@3 / SciCode Main·Sub 得分 | 纯货币 $/token（token×unit price） | (A) 独立轴（目标函数项，式 14 显式公式） | 质量-成本-延迟 3D（J=Q−γC−δL）· 云端多智能体拓扑+模型路由联合优化 | 无 | [notes](notes/2611.40631-MASA.md) |

## 四、理论（上限 + 成本口径形式化/方法论/机制设计）

| 论文 | 日期·会议 | 质量定义 | 成本定义 | 延迟定义 | 帕累托 | 代码 | 笔记 |
|---|---|---|---|---|---|---|---|
| **When-Does-Combining** (2606.27288) | 06-23 · 预印本 | quality ≤ 1−β（β 天花板） | 纯货币 dollars/query（OpenRouter metered） | 缺失（未讨论） | 质量上位界 × dollars-per-correct | 无 | [notes](notes/2606.27288-When-Does-Combining.md) |
| **Three-Types** (2612.07500) | 12-06 · 预印本 | 正确率（统一框架） | **货币($)/能耗(J，归一化) 双口径** | 缺失（仅 router decision-time 0.566–7.063ms） | 质量×成本（双口径） | 无 | [notes](notes/2612.07500-Three-Types.md) |
| **Smart-Routing** (2611.15911) | 11-13 · 预印本 | 正确率 | 纯货币 $/token（三档价） | 缺失（仅 qualitative） | 质量×成本（阈值结构分析） | 无 | [notes](notes/2611.15911-Smart-Routing.md) |
| **User-Retrials** (2602.02061) | 02-02 · 预印本 | perf（正确性分数） | 纯货币（推理费用 $，归一化） | 缺失（queue length 代理） | 单一效用 u=perf−ρ·cost（在线学习） | 无 | [notes](notes/2602.02061-User-Retrials.md) |
| **Knowing-When** (2608.24087) | 08-21 · 预印本 | accuracy | 复合（junior compute token + deferral γ + 错误惩罚） | 缺失 | 质量×成本（贝叶斯最优停止） | 待核实 | [notes](notes/2608.24087-Knowing-When.md) |
| **WISERouter** (2607.23765) | 07-20 · 预印本 | 质量（budget 约束下） | 纯货币 $（预算） | 缺失（仅 §6.2 独立评测） | 质量×成本 + O(√T) regret | 无 | [notes](notes/2607.23765-WISERouter.md) |
| **Truthful-Payment** (2610.19316) | 10-15 · 预印本 | 质量=硬约束 | 纯货币 $/token量（支付单轴） | 缺失 | 成本（支付）单轴 · 机制设计 | 无 | [notes](notes/2610.19316-Truthful-Payment.md) |
| **E2D-PMSide** (2610.19804) | 10-15 · 预印本 | 质量/成本/延迟均未按工程量纲 | 抽象损失矩阵（无量纲） | 缺失 | 弱→强级联的在线学习基础 | 无 | [notes](notes/2610.19804-E2D-PMSide.md) |
| **CIRCE** (2610.41089) | 10-23 · 预印本 | 正确率概率（复杂度/正确率估计器） | 未定义成本 | 缺失（无成本定义） | 单质量轴，无帕累托 | 无 | [notes](notes/2610.41089-CIRCE.md) |
| **TalentRL** (2610.41143) | 10-23 · 预印本 | 成功率 | 未定义成本（budget K 是技能检索预算） | 缺失 | 单质量轴（层级 RL） | 无 | [notes](notes/2610.41143-TalentRL.md) |
| **Strong-Reasoners** (2611.04098) | 11-03 · 预印本 | accuracy | 算力（token + GPU-minutes + length² 代理） | 缺失（wall time 非延迟轴） | 质量×解码预算（routing oracle 测量） | 无 | [notes](notes/2611.04098-Strong-Reasoners.md) |
| **AIM** (2611.08950) | 11-08 · 预印本 | accuracy | 纯货币 $/token | 缺失（仅 §D.1 报告） | 质量×成本 · 交互模态路由 | 无 | [notes](notes/2611.08950-AIM.md) |
| **Islands-of-Stability** (2611.37236) | 11-27 · 预印本 | 稳定性（stable/super-stable matching，非下游质量） | 未定义（"cost" 仅采样代价） | (C) 缺失（全文 0 命中） | 无质量-成本-延迟帕累托 · 在线稳定匹配理论（LLM routing 为实例） | 无 | [notes](notes/2611.37236-Islands-of-Stability.md) |
| **Routing-Auctions** (2612.08681) | 12-05 · 预印本 | task 级准确率（base accuracy） | 纯货币 $/token（三供应商公开价） | (C) 缺失（§8 列为开放项） | 质量-价格 2D + 货币剩余/利润/福利 · 供给侧定价博弈 | ✅官方 | [notes](notes/2612.08681-Routing-Auctions.md) |
| **Dynamic-Routing-Admit** (2612.25237) | 10-21 · 预印本 | routing accuracy（correctness） | 纯货币 $（benchmark 记录成本，Lagrangian 并入） | (C) 缺失（仅 §2 引一句） | 质量(accuracy)单轴（附录 D 质量-成本）· 新模型准入门禁 E²-Filter | ✅匿名 | [notes](notes/2612.25237-Dynamic-Routing-Admit.md) |
| **Why-LLM-Routing-Is-Hard** (2612.26120) | 12-16 · 预印本 | success rate / pass probability | 纯货币 $（期望推理成本，归一化） | (C) 缺失（全文 0 命中） | 质量-成本 2D（quality-cost frontier）· 统计边界分析 | 无 | [notes](notes/2612.26120-Why-LLM-Routing-Is-Hard.md) |

## 五、工业范式 / 云端多模型与级联路由（⚠️ 纯云端多模型路由/网关，降级为广义参考）

| 论文 | 日期·会议 | 质量定义 | 成本定义 | 延迟定义 | 帕累托 | 代码 | 笔记 |
|---|---|---|---|---|---|---|---|
| **FrugalGPT** (2305.05176) | 05-23 · 预印本 | accuracy/奖励 r（无显式公式） | 纯货币 $/token（c̃₂·生成+c̃₁·prompt+c̃₀） | 缺失（future work） | 质量-成本 2D（云端 API 级联） | 无 | [notes](notes/2305.05176-FrugalGPT.md) |
| **MoA** (2406.04692) | 06-24 · 预印本⚠️ | LC win rate / MT-Bench / FLASK | 纯货币 $/token（API 定价） | (A) 独立轴：tflops 代理，TTFT 仅 limitations | 质量-成本-延迟(tflops) 类比 · **⚠️多模型聚合非路由** | 官方待核实 | [notes](notes/2406.04692-MoA.md) |
| **RouteLLM** (2406.18665) | 06-24 · ICLR'25 | s(·) response quality + PGR（Eq 5–6） | 纯货币 $/token（Eq4 强模型调用% + $/百万 token） | 缺失（叙述性提及） | 质量-成本 2D（无延迟） | ✅官方 | [notes](notes/2406.18665-RouteLLM.md) |
| **RouterDC** (2409.19886) | 09-24 · NeurIPS'24 | testing accuracy（score Eq 1–2） | 未定义（附录 cost 量纲未知，取自 RouterBench） | (A) 独立轴：Time(m)=总推理时间报告列 | 质量优先 + Time 报告（无前沿） | 官方待核实 | [notes](notes/2409.19886-RouterDC.md) |
| **MixLLM** (2502.18482) | 02-25 · NAACL'25 | 0–1 质量分（回归，未给定义式） | 纯货币 $/token（式 5） | (A) 独立轴：等待时间 s_pen 独立约束 τ | 质量-成本(+等待约束) 2D | 无 | [notes](notes/2502.18482-MixLLM.md) |
| **Degenerate-Converge** (2602.03478) | 02-26 · 预印本 | utility（离散=正确率，连续=MixInstruct） | 纯货币 $（published per-query）+ 参数数 proxy | 缺失 | 质量-成本 2D（成本感知排序路由） | 官方 | [notes](notes/2602.03478-Degenerate-Converge.md) |
| **NeuralUCB** (2603.30035) | 03-24 · 预印本 | 奖励（质量折中项） | 纯货币（RouterBench 推理费用） | 缺失 | 质量-成本 2D（bandit 在线路由） | 无 | [notes](notes/2603.30035-NeuralUCB.md) |
| **CascadeDebate** (2604.12262) | 04-22 · 预印本 | accuracy（五基准多选题） | 纯货币 token 成本 + 专家成本 | 缺失（limitations 独立限制项） | 质量-成本 2D | 无 | [notes](notes/2604.12262-CascadeDebate.md) |
| **UCCI** (2605.18796) | 05-18 · 预印本 | micro-F1 | **复合：成本=H100 延迟（含延迟）** | **(B) 并入成本**（成本即延迟） | 质量×延迟(H100) 前沿 | 待核实 | [notes](notes/2605.18796-UCCI.md) |
| **RLM-Cascade** (2606.22840) | 06-22 · 预印本 | task success（pass） | 纯货币 USD/百万 token | (A) 独立报告：端到端 median/TTFT/吞吐 | 质量-成本(+延迟报告) · 生产级 cascade | 待核实 | [notes](notes/2606.22840-RLM-Cascade.md) |
| **RLCascadeRouter** (2608.15817) | 08-15 · 预印本 | 任务成功率 | API 费用 $（单位未定义） | 缺失（future work） | 质量-API 成本（云端级联） | 无 | [notes](notes/2608.15817-RLCascadeRouter.md) |
| **Signed-Rescue** (2609.07786) | 09-08 · 预印本 | AUACC | **复合：成本=实测 latency 换算（含延迟）** | **(B) 并入成本**（latency 即成本口径） | 质量×升级预算(latency) | 无 | [notes](notes/2609.07786-Signed-Rescue.md) |
| **RouteFM** (2609.37362) | 09-26 · 预印本 | 质量（reward） | 情节内归一化相对成本 | 缺失（README 明言非校准延迟） | 质量×相对成本 | 无 | [notes](notes/2609.37362-RouteFM.md) |
| **Planner-as-Router** (2609.32917) | 09-24 · 预印本 | accuracy | 纯货币 $/token（tier 单价×token） | 缺失（0 命中） | 质量×成本 | 无 | [notes](notes/2609.32917-Planner-as-Router.md) |
| **MedRouter** (2609.33119) | 09-24 · 预印本 | accuracy（单轴） | 未定义成本 | 缺失 | 单质量轴 | 无 | [notes](notes/2609.33119-MedRouter.md) |
| **FlexRouter** (2609.38585) | 09-27 · 预印本 | coverage/Success@k | 调用数代理（latency 排除在外） | 缺失 | 质量×调用数（DPP 子集） | 无 | [notes](notes/2609.38585-FlexRouter.md) |
| **CreateScore** (2610.02972) | 10-03 · 预印本 | agreement/bias（与 reference） | 纯货币 $/token | 缺失 | 质量×成本（criterion 级升级） | 无 | [notes](notes/2610.02972-CreateScore.md) |
| **Whose-turn** (2610.19292) | 10-15 · 预印本 | pass rate | 纯货币 $/token（cache 分桶） | 缺失（非正式描述） | 质量×成本（云端基准评测） | 无 | [notes](notes/2610.19292-Whose-turn.md) |
| **COMPASS** (2610.27822) | 10-20 · 预印本 | accuracy | 纯货币 USD（per-attempt model-call） | 缺失（概念性提及） | 质量×成本（agentic 训练无关路由） | 无 | [notes](notes/2610.27822-COMPASS.md) |
| **CarbonRouter** (2610.35230) | 10-21 · 预印本 | 预测质量（约束） | **碳排放 gCO2e（碳强度 CI×能耗 E，非货币）** | (A) 独立轴：TTFT 约束（prefill 计算侧估算） | 质量-碳-延迟多维（云端跨地域） | 无 | [notes](notes/2610.35230-CarbonRouter.md) |
| **ADP-HT** (2611.05835) | 11-05 · 预印本 | 解决数（bandit 目标） | 纯货币 $/token | 缺失（零命中） | 质量×成本（预算约束） | 无 | [notes](notes/2611.05835-ADP-HT.md) |
| **Route-Before** (2611.07534) | 11-08 · 预印本 | 路由正确性（fail-closed） | 操作成本（调用数+token，非$） | (A) 仅报告：median 996–2329ms | 正确性×操作成本 · ⚠️软件服务路由 | 无 | [notes](notes/2611.07534-Route-Before.md) |
| **PISA** (2611.10193) | 11-08 · 预印本 | 质量（集成路由任务） | 推理成本（归一化[0,1]） | 缺失 | 质量×推理成本（云端多模型） | 无 | [notes](notes/2611.10193-PISA.md) |
| **ARoute** (2611.13209) | 11-11 · 预印本 | precision | 纯货币 $/token | (A) 独立报告：端到端快于 cascade 2.8× | 精度×成本（batch+stream） | 无 | [notes](notes/2611.13209-ARoute.md) |
| **Ballad** (2611.17241) | 11-14 · 预印本 | 极值目标 | 纯货币 USD/token（不进目标） | 缺失 | 质量×成本（AHD bandit） | 无 | [notes](notes/2611.17241-Ballad.md) |
| **AdaptRouter** (2611.30162) | 11-22 · 预印本 | accuracy | 复合（参数加权 token 算力 + API 列表价 $） | 缺失（仅 routing time；明言 omit latency） | 质量×成本（自适应 RL） | 无 | [notes](notes/2611.30162-AdaptRouter.md) |
| **CoordRoute** (2611.34161) | 11-24 · 预印本 | 质量（报酬） | FLOPs（含路由/监控） | (A) 正交：仅组件计时 | 质量×FLOPs（共享算力预算） | 无 | [notes](notes/2611.34161-CoordRoute.md) |
| **TokenSpend** (2612.09187) | 12-07 · 预印本 | 质量（效用） | 纯货币 $/token（π_i/π_o） | 缺失（§6 明言不建模 queueing） | 质量×token 成本（云端多模型） | 无 | [notes](notes/2612.09187-TokenSpend.md) |
| **CoSTA** (2612.15189) | 12-10 · 预印本 | tier-label accuracy / macro-F1 | 纯货币 $（列表价×输出 32K） | 缺失（完全） | 质量×成本（企业多轮助手） | HF 数据 | [notes](notes/2612.15189-CoSTA.md) |
| **MoER** (2612.18311) | 12-11 · 预印本 | quality score q_m / AIQ | 复合：USD + FLOPs + 校验 prefill 费用 | (A) 独立报告：decode-free per-answer ms | 质量×成本(复合) | 待录用发布 | [notes](notes/2612.18311-MoER.md) |
| **PBShareRouter** (2612.18560) | 12-11 · 预印本 | 响应质量（benchmark 得分） | 纯货币 $/token（premium charge） | 缺失（"delay" 是计费宽限） | 质量×预算（云端多模型） | 无 | [notes](notes/2612.18560-PBShareRouter.md) |
| **CascadeRec** (2611.08566) | 11-05 · 预印本 | NDCG@10（MRR 辅助，生产 parity） | 算力/token（token-level accounting，非货币） | (A) 独立报告（定性 minimal + latency budget） | 质量(NDCG@10)×成本(token) 2D · 云端两层级联（推荐 rerank，工业部署） | ✅官方 | [notes](notes/2611.08566-CascadeRec.md) |
| **Timeout-Cascades** (2611.24324) | 11-18 · 预印本 | resolve rate（resolved/total） | 算力（GPU-hours，wall-clock GPU 计算时长） | (A) 独立轴：RQ5 单报 wall-clock，timeout 作 cost–latency knob | 质量(resolve rate)×成本(GPU-hours) 2D，延迟独立第三轴 · 云端 coding agent 超时级联 | 无 | [notes](notes/2611.24324-Timeout-Cascades.md) |
| **ADAPT** (2611.25754) | 11-19 · 预印本 | 路由准确率（specialist/general recall） | 能耗（mWh/query，CodeCarbon） | (A) 独立报告：ms/query 与 mWh 并列 | 质量×能耗×延迟 三维并列 · 云端 multi-service 检索式路由 | 无 | [notes](notes/2611.25754-ADAPT.md) |
| **Carbon-Aware-Multi-Tier** (2612.19040) | 07-23 · 预印本 | QoR（SLO 对齐度，非答案准确率） | 碳排放 gCO2e（碳强度×能耗+embodied） | (C) 缺失（仅 "latency-tolerant" 定性） | 质量(QoR)×碳(gCO2e) 2D · 云端多 tier 路由 MILP | 无 | [notes](notes/2612.19040-Carbon-Aware-Multi-Tier.md) |
| **VoI-Cascade** (2612.21516) | 12-14 · 预印本 | 期望答案质量/correctness（accuracy/F1/pass@1/win rate） | 算力（GPU-ms，归一化，非货币） | (C) 缺失（仅 GPU-ms 作成本） | 质量×成本(GPU-ms) 2D · 云端两模型级联+定价探针 | 无 | [notes](notes/2612.21516-VoI-Cascade.md) |

## 六、端边云系统/基础设施/多智能体工作流（⚠️ 非模型级路由，降级为参考）

| 论文 | 日期·会议 | 质量定义 | 成本定义 | 延迟定义 | 帕累托 | 代码 | 笔记 |
|---|---|---|---|---|---|---|---|
| **Floe** (2602.14302) | 02-26 · IEEE TPDS | 推理质量（联邦特化+logit 融合） | 未定义货币（内存/算力/能耗/通信+计算延迟） | (A) 独立轴（训练/生成侧分散） | 质量-效率（非模型级，降级） | 无 | [notes](notes/2602.14302-Floe.md) |
| **Memento-Skills** (2603.18743) | 03-26 · 预印本 | accuracy（GAIA/HLE） | 未定义成本 | 缺失 | 单质量轴 · skill router（非模型级，降级） | 待核实 | [notes](notes/2603.18743-Memento-Skills.md) |
| **Workload-Router-Pool** (2603.21354) | 03-24 · 预印本 | accuracy（task completion quality） | 算力（GPU-hours/request） | (A) 独立轴：P99 TTFT/TPOT | 质量×成本×延迟×能耗 四轴（愿景） | 无 | [notes](notes/2603.21354-Workload-Router-Pool.md) |
| **MSAO** (2604.02945) | 04-22 · 预印本 | accuracy（多模态） | 复合：FLOPs+内存（非货币） | (A) 独立优化轴：端到端 ms（含 RTT 20ms） | 质量×延迟×资源 3D · edge draft+cloud verify | 无 | [notes](notes/2604.02945-MSAO.md) |
| **MORES** (2607.08116) | 07-26 · 预印本(HKU) | 推理准确率（GSM8K/MBPP/HellaSwag） | 能耗/通信（计算+通信能量，无货币） | 缺失（仅定性 reduce communication latency） | 吞吐×能耗 · DRL 卸载调度（非模型级） | 待核实 | [notes](notes/2607.08116-MORES.md) |
| **CacheBridge** (2609.00891) | 09-26 · 预印本 | 精度保持 | 内存 MiB（mapper）+ 离线耗时 | (A) 独立轴：TTFT（Handoff/Serving 双口径） | 质量×内存×TTFT · KV 迁移（非算法） | 无 | [notes](notes/2609.00891-CacheBridge.md) |
| **Unified AI Gateway** (2609.06940) | 09-26 · 预印本 | 质量（对话） | **复合：含 RTT/传输时延** | **(B) 并入成本**；TTFT 又单报 | 质量×成本×延迟（维度定义，非复现基线） | 无 | [notes](notes/2609.06940-Unified-AI-Gateway.md) |
| **HoneyRoute** (2609.08306) | 09-26 · 预印本 | 检测质量 | per-token 服务成本（抽象单位） | (A) 独立轴：per-request budget + 38ms median | 检测质量×成本×延迟 · ⚠️蜜罐分流 | 无 | [notes](notes/2609.08306-HoneyRoute.md) |
| **RaReCache** (2610.11358) | 10-09 · 预印本 | 下游准确率 | 算力（FLOPs 比值） | (A) 独立轴：prefill speedup/TTFT | 质量×延迟，FLOPs 独立 · KV 复用（非路由） | 无 | [notes](notes/2610.11358-RaReCache.md) |
| **TokenRouter** (2610.12242) | 10-10 · 预印本 | 精度 | 未定义（随路由算法走） | (A) 独立报告：端到端完成延迟/TTFT | 吞吐×精度 · 基础设施（非算法） | 无 | [notes](notes/2610.12242-TokenRouter.md) |
| **Vesta** (2610.14686) | 10-12 · 预印本 | 无质量轴 | 计算工作量（service demand，非货币） | (A) 主目标：TTFT/completion-time | 吞吐×延迟（无质量/货币） · 调度降级 | 无 | [notes](notes/2610.14686-Vesta.md) |
| **Jev-LiteMAS** (2610.21411) | 10-16 · 预印本 | accuracy | 纯货币 $/token | (A) 独立报告：E2E latency | 质量×成本×延迟 · 多智能体工作流 | 无 | [notes](notes/2610.21411-Jev-LiteMAS.md) |
| **KV-Residency** (2610.22863) | 10-16 · 预印本 | 无质量轴 | 内存（HBM 字节/TB） | 缺失 | 内存×重构率（无质量/延迟） | 无 | [notes](notes/2610.22863-KV-Residency.md) |
| **DS-Net** (2610.23949) | 10-16 · 预印本 | 精度 | 传输 KB+带宽+内存（非货币） | (A) 独立轴：端到端 ms | 精度×传输成本×延迟 · 视觉 DNN（非 LLM）降级 | 无 | [notes](notes/2610.23949-DS-Net.md) |
| **NIOCIS** (2610.25985) | 10-18 · 预印本 | 下一跳 agreement | **复合：thinking tokens + 延迟(2.2 s/decision)** | **(B) 并入成本**（口语化） | 质量×成本(延迟并入) · ⚠️生产 SOC 决策层 | 无 | [notes](notes/2610.25985-NIOCIS.md) |
| **Mining-DesignSpace** (2610.31709) | 10-20 · 预印本 | score | 纯货币 USD | 缺失（仅 Fig.2 独立命名） | 质量×成本（多智能体设计空间） | 无 | [notes](notes/2610.31709-Mining-DesignSpace.md) |
| **EMMA** (2610.35966) | 10-21 · 预印本 | accuracy（单轴） | 未定义成本 | 缺失 | 单质量轴 · 情景记忆（非路由） | 无 | [notes](notes/2610.35966-EMMA.md) |
| **Routed-CL** (2610.38796) | 10-22 · 预印本 | normalized reward | 纯货币 $/token（cache 分桶） | 缺失 | 质量×成本 · agentic 记忆（非模型级） | 无 | [notes](notes/2610.38796-Routed-CL.md) |
| **TRIAGE** (2611.01174) | 11-02 · 预印本 | 质量（两档任务） | GPU-seconds + API $ | (A) 独立轴：TTFT/P95 + SLO | 质量×成本×延迟 · serving 升级控制（降级） | 无 | [notes](notes/2611.01174-TRIAGE.md) |
| **TraceRouter++** (2611.04878) | 11-04 · 预印本 | 安全 DSR | 未定义（报告复合） | (A) 独立报告：延迟主导计算开销 | 安全×效用 · 路由级安全干预（非模型级） | 无 | [notes](notes/2611.04878-TraceRouter++.md) |
| **Fed-MoE** (2611.07093) | 11-08 · 预印本 | Acc | 通信开销（传输字节） | 缺失 | 质量×通信开销 · 联邦训练（非推理路由） | 无 | [notes](notes/2611.07093-Fed-MoE.md) |
| **ZeroRAG** (2611.07928) | 11-10 · 预印本 | recall/RAG accuracy | 通信开销（消息数） | 缺失（排除 wall-clock） | 质量×通信 · 去中心化 P2P 检索（非模型级） | 无 | [notes](notes/2611.07928-ZeroRAG.md) |
| **Actions-EARN** (2611.11565) | 11-12 · 预印本 | 末期平均分数（单目标） | 无正式成本（候选调用次数） | 缺失（明言排除） | 单目标 · 测试时自适应（非模型级） | 无 | [notes](notes/2611.11565-Actions-EARN.md) |
| **RADE** (2611.11659) | 11-12 · 预印本 | 效用 | 复合货币（infer+retry+review） | (A) 独立硬约束：E[T(s,d)]≤T_max | 效用×风险调整成本 · 部署框架 | 无 | [notes](notes/2611.11659-RADE.md) |
| **SHADOWPREFILL** (2611.13176) | 11-11 · 预印本 | 精度 | 纯货币 $（缓存输入 10% 计费） | (A) 独立报告：switch/LLM-call time/TTFT | 精度×token 成本 · KV 系统（非算法） | 无 | [notes](notes/2611.13176-SHADOWPREFILL.md) |
| **HyCoInfer** (2611.22086) | 11-18 · 预印本 | 精度 | 未定义（仅能耗） | (A) 独立轴：TTFT/TPOT/SLO | 质量×能耗×延迟 · 云边协同（非路由） | 无 | [notes](notes/2611.22086-HyCoInfer.md) |
| **MapFlow** (2610.14688) | 10-10 · PACMMOD(SIGMOD) | 生成质量 F1（QA）/ ROUGE-L（对话/摘要） | 未定义货币（效率=延迟/吞吐/内存） | (A) 独立主目标：TTFT/prefill latency | 质量×延迟(TTFT) 2D · 跨模型 attention 复用（系统，非路由，降级） | ✅官方 | [notes](notes/2610.14688-Attention-Map-Reuse.md) |
| **Edge-Device-6G** (2611.27994) | 08-01 · 预印本 | 仅 Model Routing 分支准确率（ARC-Easy/PIQA/SciQ） | 未定义货币（效率=延迟/通信/内存/本地性六轴） | (A) 独立第一性主度量：TTFT/TPOT | 延迟×带宽×…六轴雷达 · 端-边-云实证（四范式，非单一路由，降级） | 无 | [notes](notes/2611.27994-Edge-Device-6G.md) |
| **ARGUS** (2612.27983) | 12-17 · 预印本 | 任务准确率（RULER/LongBench/BFCL/MBPP） | 算力(FLOPs)+内存(KV 预算)+质量扰动（非货币） | (A) 独立报告：TBT | 质量×资源(KV/FLOPs) 2D，co-runner FPS 保护 · 端侧 KV 压缩运行时（降级） | 无 | [notes](notes/2612.27983-Contention-Aware-On-Device.md) |
| **CoolFill** (2612.28004) | 12-17 · 预印本 | 未定义（无质量轴） | 未定义货币（"cost"=延迟秒+热） | (A) 独立主目标：Post-Tool TTFT × BG delivery latency | 前景延迟×后台延迟 λ 前沿 · 端侧热感知 co-serving（降级） | 无 | [notes](notes/2612.28004-Thermal-Aware-Co-Serving.md) |

## 七、评测/审计基准

| 论文 | 日期·会议 | 质量定义 | 成本定义 | 延迟定义 | 帕累托 | 代码 | 笔记 |
|---|---|---|---|---|---|---|---|
| **RouterBench** (2403.12031) | 03-24 · 预印本 | accuracy（0/1 或归一化，Appendix A.4） | 纯货币 $/token（API/Together/You.com 定价） | 缺失（§6 自认仅成本-质量） | 质量-成本 2D（NDCH+AIQ） | 官方待核实 | [notes](notes/2403.12031-RouterBench.md) |
| **LLMRouterBench** (2601.07206) | 01-26 · 预印本 | AvgAcc/Gain/Gap（Eq 11/15/16） | 纯货币 $（OpenRouter/官方价） | (A) 近似第三轴（indicative 非正式） | 质量×成本 2D | ✅官方 | [notes](notes/2601.07206-LLMRouterBench.md) |
| **TwinRouterBench** (2605.18859) | 05-26 · 预印本 | 任务成功 | 纯货币 $（token/API，cache 分桶） | 缺失（零命中） | 质量×成本 2D（step 级 agentic） | ✅官方 | [notes](notes/2605.18859-TwinRouterBench.md) |
| **Pyramid-MoA** (2602.19509) | 12-26 · 预印本 | accuracy（二值，式 3） | 纯货币 $/token（USD/百万 token） | 缺失（明确排除 latency） | 质量×成本 2D · 回顾性实证对照 | 无 | [notes](notes/2602.19509-Pyramid-MoA.md) |
| **Dynamic-Routers** (2610.02762) | 10-03 · 预印本 | 质量（商业路由器评测方法学） | 纯货币 $/token | 缺失 | 质量×成本（成本/质量配对审计） | 无 | [notes](notes/2610.02762-Dynamic-Routers.md) |
| **Eval-Escalation** (2610.07354) | 10-08 · 预印本 | 质量（级联路由信号评估） | 算力（归一化计算量代理） | 缺失 | 质量×成本（评估方法学） | 无 | [notes](notes/2610.07354-Eval-Escalation.md) |
| **Routing-Meta-Leak** (2610.09981) | 10-09 · 预印本 | accuracy | 纯货币 $/request | 缺失（timing channels out of scope） | 质量×成本（隐私审计） | 无 | [notes](notes/2610.09981-Routing-Meta-Leak.md) |
| **Audit-Escalation** (2610.21270) | 10-16 · 预印本 | 质量（升级误诊审计） | 误分类代价矩阵（5:1，非货币） | 缺失（trace 日志顺带） | 质量×升级代价 · 医疗审计 | 无 | [notes](notes/2610.21270-Audit-Escalation.md) |
| **Who-Pays** (2610.23249) | 10-16 · 预印本 | 准确率 | 算力（升级率 ρ 代理 + GPU Wh/hours） | (A) 独立实测（不参与决策） | 准确率×升级率 · 端端级联+审计 | 无 | [notes](notes/2610.23249-Who-Pays.md) |
| **SkillEval** (2610.28767) | 10-20 · 预印本 | 准确率 | 算力（GFLOPs/query） | 缺失 | 质量×算力（评估框架+云侧路由） | 无 | [notes](notes/2610.28767-SkillEval.md) |
| **AgentOrch** (2610.33375) | 10-20 · 预印本 | Orchestration Accuracy | LLM calls/tokens 代理 | 缺失 | 质量×推理开销（工作流编排基准） | 无 | [notes](notes/2610.33375-AgentOrch.md) |
| **MARC** (2611.20417) | 11-15 · 预印本 | 可靠性×部署 | 服务成本 $/query | 缺失（未计价经济成分被排除） | 可行性门禁（非算法） | 无 | [notes](notes/2611.20417-MARC.md) |
| **RouteabilityBench** (2611.34825) | 11-24 · 预印本 | 参数代理（非真实价格） | 参数代理 | 缺失 | routeability 门禁 | 无 | [notes](notes/2611.34825-RouteabilityBench.md) |
| **CodeRouteBench** (2612.10245) | 12-07 · 预印本 | 可替代性（AIQ） | 纯货币 $/token | 缺失 | 质量约束成本最优 | ✅官方 | [notes](notes/2612.10245-CodeRouteBench.md) |
| **CascadeLedger** (2610.20668) | 12-07 · 预印本 | 任务正确率（归一化答案匹配 m_task） | 复合：声明资源单位(ledger units)+声明延迟分量(accounting ms) | (B) 并入成本（声明式账务时间，非实测 serving） | 质量×声明成本 2D · 级联账本审计框架（降级） | 无 | [notes](notes/2610.20668-CascadeLedger.md) |
| **VidRouteBench** (2611.28099) | 11-17 · 预印本 | 冻结标量质量目标（9 维，BT 校准 68.7%） | 货币 $/clip（GPU-seconds×$1.5/GPU-hour） | (C) 缺失（全文无 latency） | 多目标质量(9 维)×成本($) 2D · 视频生成路由基准（非 LLM）+ OPMU | ✅官方 | [notes](notes/2611.28099-VidRouteBench.md) |
| **RouteLeak** (2612.23842) | 12-15 · 预印本 | 未定义（无质量轴，评 AUC/identification accuracy） | 未定义（无成本轴） | 延迟=侧信道观测信号（非路由帕累托轴） | 无质量-成本-延迟帕累托 · cache-aware router 时序侧信道审计 | ✅官方 | [notes](notes/2612.23842-Contention-Leakage.md) |

## 核心结论（三列口径总结）

1. **成本=纯货币/算力/能耗、延迟独立轴的「干净三维」**：ConsRoute（计算量+端到端 ms）、HybridInfer（USD+ms）、ProgRouter（能耗 J+执行时间 s）、MSAO（FLOPs+内存+ms）、PACE（token/$ 约束+PTFR 目标）、MASA（token/$ 成本+式 14 延迟，三轴显式分离）、ADAPT（能耗 mWh+延迟 ms 并列）、Timeout-Cascades（GPU-hours 成本+wall-clock 延迟独立第三轴）；另有 MoA 以 tflops 作延迟代理（方法为多模型聚合，非路由）。
2. **latency-aware「延迟=目标/效率轴」而非成本成分**：RouterWorld（效率=延迟、无货币，端端口径原生）、PACE（PTFR 主目标、token/$ 约束）、Timeout-Cascades（timeout 作 cost–latency knob、RQ5 单报 wall-clock）——口径表如实标「A 独立轴（第一性目标/效率轴）」，不得记作「并入成本」。
3. **成本含延迟、非干净分离**：Unified AI Gateway（含 RTT/传输时延）、Self-REF（"GPU hours and latency"）、Floe（训练侧通信+计算延迟）、UCCI（成本=H100 延迟）、Signed-Rescue（成本按实测 latency 换算）、Feasibility-Condition（κ 折叠延迟）、CascadeLedger（声明式延迟分量 accounting ms 计入 declared cost）。Hera §6.2、NIOCIS、CascadeRec §2(3) 措辞含糊需标注。
4. **端端=质量-延迟**：RouterWorld 是首个原生质量×延迟 2D、无货币成本的端端基准；ConsRoute/HybridInfer/PACE/MSAO 等端边云 3D 去掉成本轴可退化出端端 2D。除此之外无专门端端设备路由论文。
5. **碳成本（碳排放 gCO2e，非货币）**：CarbonRouter（碳强度 CI×能耗 E，延迟=TTFT 独立成轴）与 Carbon-Aware-Multi-Tier（碳强度×能耗+embodied，延迟缺失）——都是「质量-碳」口径而非货币成本，需在 device-router-bench 单独建碳/能耗轴。
6. **其余云端/级联/agent 多步/工业论文（90+ 篇）成本=货币/算力/能耗/通信（不含延迟）、延迟缺失或仅报告**，只能作「质量-成本」二维基线；两条前沿都需在 device-router-bench 补测延迟。
7. 代码可跑/有官方仓库：Pro-Router、RouteLLM、RouteWeaver、GraphPlanner、BABR、CodeRouteBench、LLMRouterBench、TwinRouterBench、BudgetMem、Degenerate-Converge、CascadeRec、Delegent、MapFlow、Routing-Auctions、VidRouteBench、Contention-Leakage（官方/复现包）；其余无公开代码或待核实。

> 完整逐篇成本实质 + 是否含延迟 + 延迟三选一总表见 `成本延迟口径辨析.md`。

> ⚠️ `notes/2607.08116-MORES.md` 在仓库中是网络失败的下载错误日志（非有效笔记），MORES 行依据 `raw/2607.08116-MORES.{txt,html}` 全文补写。