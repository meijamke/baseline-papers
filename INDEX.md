# 分类主清单（端边云 / 端端 / agent多步 / 理论 / 工业 / 系统 / 审计）

> 覆盖 `notes/` 全部 48 篇精读笔记（21 篇核心 + 27 篇扩展）。每篇的**质量/成本/延迟定义**均来自全文精读（引原文），详见 `notes/`。⚠️=降级（非模型级路由，或纯云端多模型路由/网关，仅广义参考）。「延迟」一列能一眼看出文献缺口。分类口径与「成本是否含延迟」逐字复核见 `成本延迟口径辨析.md`。

## 一、端边云模型路由（真实设备/边缘/云端拓扑的模型级路由，最贴近 edge-router）

| 论文 | 日期·会议 | 质量定义 | 成本定义 | 延迟定义 | 帕累托 | 代码 | 笔记 |
|---|---|---|---|---|---|---|---|
| **Hera** (2605.24598) | 05-23 · 预印本 | 任务成功率（0/1，%）"average task success rate" | 两层：RL=云调用次数；评测=云 API 费用 $（Table 1 "Cost (10⁻³ $)"） | 端到端轨迹延迟(秒,墙钟) Table "Time (s)"，**仅报告不进目标**；§6.2 说 "cost includes … latency" 措辞含糊 | 质量-成本 2D（延迟仅报告） | 无 | [notes](notes/2605.24598-Hera.md) |
| **ConsRoute** (2603.21237) | 03-22 · 预印本 | Acc="average correctness of responses"（exact match / LLM judge） | "activated model parameters × generated tokens"（**计算量，非$**） | "end-to-end latency, includes computation time and communication delays"（ms） | **质量-成本-延迟 3D** | 无 | [notes](notes/2603.21237-ConsRoute.md) |
| **Pro-Router** (2608.28726) | 08-28 · AAAI'27 | AUROC / shipping-acc / PGR | **未定义货币成本**（仅算力/吞吐/资源占用） | 路由信号 2–3ms + serving ms + 吞吐(req/s) + RTT 鲁棒 | 质量-延迟-吞吐（**成本轴缺位**） | ✅可跑 | [notes](notes/2608.28726-Pro-Router.md) |
| **HybridInfer** (2609.30270) | 07-14 · 预印本 | BERTScore-F1（语义相似度） | USD/query（cloud 0.0053） | 总延迟 ms + TTFT（奖励含 w_l·ℓ 项） | **质量-成本-延迟 3D** | 404 | [notes](notes/2609.30270-HybridInfer.md) |
| **BABR** (2612.02027) | 12-01 · AAAI'27 | 正确率（MMLU exact option-letter / HotpotQA normalized exact match，二值） | 轨迹成本=累计模型调用 + 人工 deferral（A10 等值 GPU-seconds，云端 $ 换算） | 缺失（仅 intro 一句） | 轨迹成本-自动化覆盖率（质量作约束） | ✅官方 | [notes](notes/2612.02027-BABR.md) |
| **Hybrid-LLM** (2404.14618) | 04-22 · ICLR'24 | BART score q(z)；quality gap H(x)=q(S(x))−q(L(x)) | cost advantage=路由到小模型的查询占比（**无量纲代理，非货币**） | 缺失（§4.4 router latency 仅证开销可忽略） | 质量-成本 2D | 无 | [notes](notes/2404.14618-Hybrid-LLM.md) |
| **Self-REF** (2410.13284) | 10-17 · 预印本(v3 2025-06) | accuracy（预测正确性 ŷ=y，无显式公式） | **复合："GPU hours and latency"（含延迟）** | **并入成本**；per-token latency 又单报 | 质量-成本(延迟并入) 2D | 无 | [notes](notes/2410.13284-Self-REF.md) |
| **RSI-Router** (2609.34712) | 09-28 · 预印本 | 成功率 % / reward（WebShop 0–1） | USD（官方价 + 小模型 1:30） | 未定义 | 质量-成本 2D（端边云两档） | 无 | [notes](notes/2609.34712-RSI-Router.md) |

## 二、端端（质量-延迟）

**暂无任何论文直接给出「端端=质量-延迟」的显式帕累托**（端端是质量-延迟-成本的真子集，属创新/差异化空间，非文献已有）。Self-REF 的 latency 已并入成本、MoA 以 tflops 作延迟代理，均非原生「质量-延迟」端端路由。

## 三、Agent 多步路由（step 级，多为质量-成本）

| 论文 | 日期·会议 | 质量定义 | 成本定义 | 延迟定义 | 帕累托 | 代码 | 笔记 |
|---|---|---|---|---|---|---|---|
| **ProgRouter** (2608.25992) | 08-26 · EMNLP'26 Findings | P(w)="Final task outcome"（pass rate/citation） | **GPU 能耗 E(m_t)（焦耳 J）** | 执行时间 Γ(m_t)（s，作约束/惩罚） | 质量-能耗-时间（约束式 3D） | 无 | [notes](notes/2608.25992-ProgRouter.md) |
| **GraphPlanner** (2604.23626) | 04-26 · ICLR'26 | task utility（acc/pass@1/CEM） | 货币 token×单价 $（Table 10 + compute_cost()） | 未定义 | 质量-成本 2D | ✅(需NIM key) | [notes](notes/2604.23626-GraphPlanner.md) |
| **RouteWeaver** (2610.19705) | 10-14 · 预印本 | r_task∈{1,0,−1}→accuracy | 货币 token×固定参考价 $（排除 router 自身） | 未定义 | 质量-成本 2D | ✅官方 | [notes](notes/2610.19705-RouteWeaver.md) |
| **RIVET** (2610.23239) | 10-16 · 预印本 | 任务成功（二值 y∈{0,1}）/ accuracy+EM | API token 价格 $ | 未定义 | 质量-成本 2D | 无 | [notes](notes/2610.23239-RIVET.md) |
| **Handoff Curves** (2610.15993) | 10-11 · 预印本 | 二值任务成功 Y∈{0,1} | 账单 $（provider bills） | 未定义（step=回合索引） | 质量-成本 2D | 无 | [notes](notes/2610.15993-Handoff-Curves.md) |
| **CERA-MoA** (2609.18779) | 09-16 · 预印本 | r_base∈[0,1]（判等/通过率） | **无货币成本**（效率=Avg.Tokens+激活 agent 数） | 仅路由开销 11.87ms（无端到端） | 质量-效率 2D | 无 | [notes](notes/2609.18779-CERA-MoA.md) |
| **Relay-Router** (2612.10269) | 12-07 · 预印本 | 任务 pass rate（Pass(ξ)，二值） | 货币 $/token（prefix-cache 四档计费） | 缺失（TTL 是计费机制非延迟轴） | 质量-成本 2D（pass 约束） | 无 | [notes](notes/2612.10269-Relay-Router.md) |

## 四、理论（上限 + 成本口径形式化/方法论）

| 论文 | 日期·会议 | 质量定义 | 成本定义 | 延迟定义 | 帕累托 | 代码 | 笔记 |
|---|---|---|---|---|---|---|---|
| **When Does Combining…** (2606.27288) | 06-25 · 预印本 | accuracy ≤ 1−β（共失败率上限） | dollars-per-correct（OpenRouter metered） | 未讨论 | 质量-成本(美元)，延迟缺 | 有脚本无URL | [notes](notes/2606.27288-When-Does-Combining.md) |
| **Three Types** (2612.07500) | 12-04 · 预印本 | q_ij∈[0,1] 响应质量（LLMRouterBench 分） | 货币($) 或 估算能耗(J，归一化) | 缺失（仅 router decision-time ms） | 质量-成本 2D（MCR/ICR/ACR 三口径） | 无 | [notes](notes/2612.07500-Three-Types.md) |
| **Smart Model Routing** (2611.15911) | 11-11 · 预印本 | q_i(x)∈[0,1]（偏好分/exact-match/rubric，抽象） | 纯货币 $/token（三档价） | 缺失（仅 qualitative） | 成本-质量 2D | 无 | [notes](notes/2611.15911-Smart-Routing.md) |

## 五、工业范式（云端模型路由 / 在线方法，无端/边拓扑）（⚠️ 纯云端多模型路由/网关，降级为广义参考）

| 论文 | 日期·会议 | 质量定义 | 成本定义 | 延迟定义 | 帕累托 | 代码 | 笔记 |
|---|---|---|---|---|---|---|---|
| **FrugalGPT** (2305.05176) | 2023-05-09 · 预印本 | 任务性能 r(a,â)（accuracy，无显式公式） | 纯货币 $/token（c̃₂·生成+c̃₁·prompt+c̃₀ 固定） | 缺失（future work 提及） | 质量-成本 2D | 无 | [notes](notes/2305.05176-FrugalGPT.md) |
| **RouteLLM** (2406.18665) | 06-26 · 预印本 | r(平均响应质量)/PGR | 强模型调用%（Eq.4）+ $/token（Sec 5.4） | 缺失（未定义） | 质量-成本 2D | ✅(待核实) | [notes](notes/2406.18665-RouteLLM.md) |
| **MoA** (2406.04692) | 06-07 · 预印本 | LC win rate（AlpacaEval 2.0） | 纯货币 $/token（API 定价） | 独立轴（tflops 代理，Fig 5b） | 质量-成本-延迟(tflops 代理)，⚠️ **非路由（多模型聚合）** | ✅(待核实) | [notes](notes/2406.04692-MoA.md) |
| **RouterDC** (2409.19886) | 09-30 · NeurIPS'24 | testing accuracy（正确率） | 未定义（附录 cost，量纲未知） | 独立轴（总推理时间 Time(m)） | 质量优先（accuracy 为主，无显式前沿） | ✅(待核实) | [notes](notes/2409.19886-RouterDC.md) |
| **RLCascadeRouter** (2608.15817) | 08-16 · 预印本 | 最后选中模型 benchmark 得分（10 任务宏平均） | API 费用 $（**单位未定义**） | 未定义 | 质量-成本 2D | 无 | [notes](notes/2608.15817-RLCascadeRouter.md) |
| **RouteFM** (2609.37362) | 09-29 · 预印本 | realized quality∈[0,1] | 情节内归一化相对成本 | 未定义 | 质量-相对成本 2D | ✅可跑 | [notes](notes/2609.37362-RouteFM.md) |
| **CarbonRouter** (2610.35230) | 10-26 · 预印本 | 预测答案质量 Q∈[0,1]（约束，R2-Router 分） | **碳排放 gCO2e = 碳强度 CI×能耗 E（非货币/非 FLOPs/非内存）** | TTFT 独立约束（仅 prefill 计算侧估算，非端到端） | **质量-碳-延迟 3D（多维）** | 匿名仓库(未核实) | [notes](notes/2610.35230-CarbonRouter.md) |
| **ADP-HT** (2611.05835) | 11-04 · 预印本 | solve∈{0,1}（停机前解决任务数） | 纯货币 $/token（Eq.1 ρ_in·ℓ_in+ρ_out·ℓ_out） | 缺失 | 预算约束最大化解决数 | 无 | [notes](notes/2611.05835-ADP-HT.md) |
| **PISA** (2611.10193) | 11-06 · WWW'27 | 正确概率 X_m∈{0,1}（macro-avg） | 推理成本（归一化[0,1]） | 缺失 | 质量-成本 2D（HV 前沿） | 无 | [notes](notes/2611.10193-PISA.md) |
| **ARoute** (2611.13209) | 11-09 · 预印本 | accuracy（答案是否正确） | 纯货币 $/token（Eq.3） | 独立报告（快于 cascade 2.8×，非帕累托轴） | 精度-成本 2D | 无 | [notes](notes/2611.13209-ARoute.md) |
| **Ballad** (2611.17241) | 11-12 · 预印本 | 任务目标 f_P（arm=上尾分位 q_p(ℓ)） | 纯货币 USD/token（**不进目标**） | 缺失 | 质量-成本 2D（报告） | 无 | [notes](notes/2611.17241-Ballad.md) |
| **AdaptRouter** (2611.30162) | 11-23 · 预印本 | native quality=accuracy | 参数加权 token（算力）+ API 列表价 $（复合） | 缺失（仅 routing time） | 质量-成本 2D | 无 | [notes](notes/2611.30162-AdaptRouter.md) |
| **CoordRoute** (2611.34161) | 11-25 · 预印本 | satisfaction∈[0,1]（LLM-judge） | FLOPs（含路由/监控） | 明确正交（仅组件计时） | 满足度-算力 2D | 无 | [notes](notes/2611.34161-CoordRoute.md) |
| **TokenSpend** (2612.09187) | 12-05 · 预印本 | 任务 resolve 概率 S∈{0,1} | 货币 $/token（π_i/π_o，Haiku 4.5 价） | 缺失 | 质量-成本 2D | 无 | [notes](notes/2612.09187-TokenSpend.md) |
| **MoER** (2612.18311) | 12-11 · 预印本 | quality score q_m（逐题判分）+ AIQ/Score@BS/Sav95% | 复合（USD + FLOPs + 校验 prefill 费用） | 独立报告（非帕累托轴） | 质量-成本 2D | 拟录用后发布(不可访) | [notes](notes/2612.18311-MoER.md) |
| **CoSTA** (2612.15189) | 12-10 · 预印本 | tier-label accuracy/macro-F1（路由 tier 判准代理） | 纯货币 $（列表价×假定输出预算 32K） | 完全缺失 | 质量-成本 2D + CARS | HF 数据集+ckpt | [notes](notes/2612.15189-CoSTA.md) |
| **PBShareRouter** (2612.18560) | 12-11 · 预印本 | 平均响应质量 + P10/Worst 覆盖 | 货币 $（premium charge） | 缺失 | 质量-预算 2D | 无 | [notes](notes/2612.18560-PBShareRouter.md) |

## 六、端边云系统/基础设施（⚠️ 非模型级路由，降级为参考）

| 论文 | 日期·会议 | 说明 | 质量 | 成本 | 延迟 | 笔记 |
|---|---|---|---|---|---|---|
| **CacheBridge** (2609.00891) | 09-01 · 预印本 | KV 迁移（模型切换基础设施） | retention% | mapper 内存 MiB（非$，含离线构造耗时） | TTFT | [notes](notes/2609.00891-CacheBridge.md) |
| **Unified AI Gateway** (2609.06940) | 09-07 · 预印本 | 端边云定义框架（解析仿真，无实现） | fidelity/SLO（约束） | **复合：含 RTT/传输时延（延迟并入成本）** | TTFT（又单报，与成本重叠） | [notes](notes/2609.06940-Unified-AI-Gateway.md) |
| **Floe** (2602.14302) | 02-15 · IEEE TPDS | 联邦特化 + logit 融合（非选型） | BBH accuracy | 未定义货币（内存/算力/能耗/通信+计算延迟，**含训练侧延迟成分**） | 训练/生成延迟 | [notes](notes/2602.14302-Floe.md) |
| **HyCoInfer** (2611.22086) | 11-17 · 预印本 | 同模型异构加速器调度（非多模型选型） | 下游 accuracy | 未定义（仅能耗） | TTFT/TPOT/SLO | [notes](notes/2611.22086-HyCoInfer.md) |
| **DS-Net** (2610.23949) | 10-09 · 预印本 | 端-云视觉 DNN 切分（非 LLM） | Top-1/mAP | 传输 KB+带宽+内存 | 端到端 ms | [notes](notes/2610.23949-DS-Net.md) |
| **TokenRouter** (2610.12242) | 10-08 · NeurIPS'26 poster | token 级路由 serving 框架 | 未定义（借路由算法口径，§5.4 用 accuracy） | 未定义 | 端到端完成延迟/TTFT（独立报告，不进目标） | [notes](notes/2610.12242-TokenRouter.md) |
| **SHADOWPREFILL** (2611.13176) | 11-09 · 预印本 | per-step 路由的影子 KV 预填充 | accuracy（不改变路由决策） | 纯货币 $（缓存输入 10% 计费） | switch-call latency/TTFT（独立轴） | [notes](notes/2611.13176-SHADOWPREFILL.md) |

## 七、评测/审计基准

| 论文 | 日期·会议 | 说明 | 质量 | 成本 | 延迟 | 笔记 |
|---|---|---|---|---|---|---|
| **RouterBench** (2403.12031) | 2024-03-18 · 预印本 | 首个标准化多 LLM 路由评测框架（NDCH+AIQ） | accuracy/评分（0/1 或归一化[0,1]） | 纯货币 $/token | 缺失（未定义） | [notes](notes/2403.12031-RouterBench.md) |
| **LLMRouterBench** (2601.07206) | 01-12 · 预印本 | 大规模路由评测基准 + 统一框架 | accuracy（Acc(a,d)） | 货币 API $ | 近似独立第三轴（非正式，token×吞吐估算） | [notes](notes/2601.07206-LLMRouterBench.md) |
| **TwinRouterBench** (2605.18859) | 05-14(v5 10-24) · 预印本 | step 级 agentic 路由评测基准 | 任务成功/resolve rate | token/API 货币 $ | 完全缺失 | [notes](notes/2605.18859-TwinRouterBench.md) |
| **MARC** (2611.20417) | 11-16 · 预印本 | 审计/承诺框架（**非路由算法**） | selective risk（条件错误率，约束） | 服务成本 $/query | 未定义 | [notes](notes/2611.20417-MARC.md) |
| **RouteabilityBench** (2611.34825) | 11-25 · NeurIPS'26 | 路由可行性审计（RAP 5 诊断） | routeability（performance matrix 正确性） | 参数代理（非真实价格） | 未定义 | [notes](notes/2611.34825-RouteabilityBench.md) |
| **CodeRouteBench** (2612.10245) | 12-07 · 预印本 | 质量约束成本最优路由基准（AIQ） | 二值 acceptability（可替代参考模型） | 纯货币 $/token | 未定义 | [notes](notes/2612.10245-CodeRouteBench.md) |

## 核心结论（三列口径总结）

1. **成本=纯货币/算力/能耗、且延迟独立轴的「干净三维」**：ConsRoute（计算量成本+端到端 ms）、HybridInfer（USD+ms）、ProgRouter（能耗 J+执行时间 s）；另有 MoA 以 tflops 作延迟代理（但方法为多模型聚合，非路由）。
2. **成本含延迟、非干净分离**：Unified AI Gateway（成本含 RTT/传输时延）、Self-REF（成本="GPU hours and latency"）、Floe（含通信+计算延迟的训练侧成分）。Hera 的 §6.2 一句 "cost includes … latency" 与 Table 分列 Cost($)/Time(s) 冲突（实际评价口径分离，需标注）。
3. **CarbonRouter 成本=碳排放（gCO2e，碳强度 CI×能耗 E）**，是「质量-碳-延迟」多维而非货币成本；延迟=TTFT 仅 prefill 计算侧估算（非端到端）。
4. **端端=质量-延迟显式帕累托无任何论文直接提供**（端端是质量-延迟-成本的真子集，属创新、非差异化）。
5. **其余云端/级联/agent 多步/工业论文（30+ 篇）成本=货币/算力/能耗（不含延迟）、延迟缺失或仅报告**，只能作「质量-成本」二维基线；两条前沿都需在 device-router-bench 补测延迟。
6. 代码可跑：Pro-Router、RouteWeaver、GraphPlanner、RouteFM（核实可安装运行）；BABR / CodeRouteBench 官方仓库存在（未实测运行）；其余无公开代码或待核实。

> 完整逐篇成本实质 + 是否含延迟 + 延迟三选一总表见 `成本延迟口径辨析.md`。