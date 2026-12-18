# 分类主清单（端边云 / 端端 / 理论 / 工业 / 系统 / 审计）

> 每篇的**质量/成本/延迟定义**均来自全文精读（引原文），详见 `notes/`。⚠️=降级（非模型级路由）。「延迟」一列能一眼看出文献缺口。

## 一、端边云模型路由（真正的模型级路由，最贴近 edge-router）

| 论文 | 日期·会议 | 质量定义 | 成本定义 | 延迟定义 | 帕累托 | 代码 | 笔记 |
|---|---|---|---|---|---|---|---|
| **Hera** (2605.24598) | 05-23 | 任务成功率（0/1，%） | RL=云调用次数；评测=云 API 费用(10⁻³$) | 端到端轨迹延迟(秒)，**仅报告不进目标** | 质量-成本 2D | 无 | [notes](notes/2605.24598-Hera.md) |
| **ConsRoute** (2603.21237) | 03-22 | 平均正确率（exact/LLM-judge） | 激活参数×生成 token（计算量，非$） | 端到端=计算+通信 ms | **质量-成本-延迟 3D** | 无 | [notes](notes/2603.21237-ConsRoute.md) |
| **Pro-Router** (2608.28726) | 08-28 · AAAI'27 | AUROC / PGR / shipping-acc | **未定义货币成本**（仅算力/吞吐） | 信号 2–3ms + serving ms + 吞吐 | 质量-延迟-吞吐 | ✅可跑 | [notes](notes/2608.28726-Pro-Router.md) |
| **HybridInfer** (2609.30270) | 07-14 | BERTScore-F1（语义相似度） | USD/query（cloud 0.0053） | 总延迟 ms + TTFT | **质量-成本-延迟 3D** | 404 | [notes](notes/2609.30270-HybridInfer.md) |
| **ProgRouter** (2608.25992) | 08-26 · EMNLP'26 | P(w)∈[0,1]（pass rate/citation） | **GPU 能耗（焦耳 J）** | 执行时间 Γ(秒)（预算/惩罚） | 质量-能耗-时间（约束式近 3D，⚠️agent 多步，非端边云拓扑） | 无 | [notes](notes/2608.25992-ProgRouter.md) |
| **RLCascadeRouter** (2608.15817) | 08-16 | LLMRouterBench 十任务得分宏平均 | API cost（**单位未定义**） | 未定义 | 质量-成本 2D（⚠️纯云端级联，非端边云） | 无 | [notes](notes/2608.15817-RLCascadeRouter.md) |
| **Hybrid-LLM** (2404.14618) | 04-22 · ICLR'24 | 推理质量（预测难度 + 期望质量） | **复合**：§2 定义列 latency/FLOPs/energy，实际用「小模型路由占比」代理 | 仅路由开销 latency（表2，无端到端） | 质量-成本 2D（edge 小模型↔cloud 大模型，Fig.2 端边云） | 无 | [notes](notes/2404.14618-Hybrid-LLM.md) |
| **Self-REF** (2410.13284) | 10-17 | 置信度分数路由准确率 | **复合**：§6 cost=GPU hours + latency | 并入成本（另报 per-token latency，表1） | 质量-成本（routing rate 代理）2D（本地小模型→云大模型） | 无 | [notes](notes/2410.13284-Self-REF.md) |

## 二、Agent 多步路由（step 级，多为质量-成本）

| 论文 | 日期·会议 | 质量定义 | 成本定义 | 延迟定义 | 帕累托 | 代码 |
|---|---|---|---|---|---|---|
| **GraphPlanner** (2604.23626) | 04-26 · ICLR'26 | task utility（acc/pass@1/CEM） | 货币 token×单价 $ | 未定义 | 质量-成本 2D | ✅(需NIM key) |
| **RouteWeaver** (2610.19705) | 10-14 | r_task∈{1,0,−1}→accuracy | 货币 token×固定参考价 $ | 未定义 | 质量-成本 2D | ✅官方 |
| **RIVET** (2610.23239) | 10-16 | 任务成功/accuracy/EM | API token 价格 $ | 未定义 | 质量-成本 2D | 无 |
| **Handoff Curves** (2610.15993) | 10-11 | 二值任务成功 | 账单 $（provider bills） | 未定义（step=回合索引） | 质量-成本 2D | 无 |
| **CERA-MoA** (2609.18779) | 09-16 | r_base∈[0,1]（判等/通过率） | 效率=Avg.Tokens+激活 agent 数 | 仅路由开销 11.87ms | 质量-效率 2D | 无 |
| **CoordRoute** (2611.34161) | 11-25 | satisfaction∈[0,1]（LLM-judge） | FLOPs（含路由/监控） | 明确正交（组件计时） | 满足度-算力 2D（⚠️纯云端服务集群，非 agent 多步） | 无 |
| **Relay-Router** (2612.10269) | 12-07 | strong-model pass rate（任务质量） | 纯货币($/token，prefix-cache 四档计费) | 缺失 | 质量-成本 2D | 无 |

## 三、理论上限

| 论文 | 质量定义 | 成本定义 | 延迟 | 帕累托 | 代码 |
|---|---|---|---|---|---|
| **When Does Combining…** (2606.27288) | accuracy ≤ 1−β（共失败率上限） | dollars-per-correct（OpenRouter metered） | **未讨论** | 质量-成本(美元)，延迟缺 | 有脚本无URL |
| **Three-Types** (2612.07500) | q∈[0,1] response quality（LLMRouterBench 标签） | 纯货币($/query；§5.7 附能耗 J) | 缺失 | 质量-成本 2D | 无 |
| **BABR** (2612.02027) | selective risk/coverage 约束（loss∈[0,1]） | 算力(GPU-hours，GPT 费换算 A10 GPU-hour) | 缺失 | 质量(风险/覆盖率约束)-轨迹成本 2D | ✅官方 |
| **ADP-HT** (2611.05835) | 任务解决概率（success prob） | 纯货币($/token，预算 USD) | 缺失 | 质量(求解数)-成本(预算) 2D | 无 |
| **PBShareRouter** (2612.18560) | response quality（default-relative gain） | 纯货币(premium 收费 USD) | 缺失 | 质量-成本 2D | 无 |
| **Smart-Routing** (2611.15911) | q_i(x)∈[0,1]（聚合质量下限 Q_min） | 纯货币($/token) | 缺失(latency=externality) | 质量-成本 2D | 无 |

## 四、工业范式

| 论文 | 质量定义 | 成本定义 | 延迟 | 帕累托 | 代码 |
|---|---|---|---|---|---|
| **RSI-Router** (2609.34712) | 成功率/reward | USD（官方价 + 小模型 1:30） | 未定义 | 质量-成本 2D | 无 |
| **RouteFM** (2609.37362) | realized quality∈[0,1] | 情节内归一化相对成本 | 未定义 | 质量-相对成本 2D | ✅可跑 |
| **FrugalGPT** (2305.05176) | accuracy（reward r(·,·) 对齐正确答案） | 纯货币($/token：提示+生成+固定费) | 缺失 | 质量-成本 2D | 无 |
| **RouteLLM-Paper** (2406.18665) | 偏好分数（MT-Bench/BT 偏好数据） | 纯货币($/token) | 缺失 | 质量-成本 2D | 无 |
| **MoA** (2406.04692) | LC win rate（GPT-4 评） | 纯货币($/token) | 独立(tflops 作 latency 代理) | 质量-成本 2D + 质量-tflops 2D（分开） | ✅官方 |
| **RouterDC** (2409.19886) | 任务正确率（acc，ID/OOD） | 算力(调用 LLM 推理量) | 独立(总推理时间，粗粒度) | 质量单目标 + 质量-时间 | ✅官方 |
| **MoER** (2612.18311) | 质量分数 r∈[0,1] | 混合(公开套件 USD + OpenSpec active FLOPs) | 独立(仅测量) | 质量-成本 2D | 无 |
| **CoSTA** (2612.15189) | tier-label accuracy（CARS） | 纯货币($/token) | 缺失 | 质量-成本 2D | 无 |
| **PISA** (2611.10193) | 任务性能（宏平均 hypervolume） | 纯货币(USD/query) | 缺失 | 质量-成本 2D | 无 |
| **Ballad** (2611.17241) | 启发式分数（稀有高分优先） | 纯货币($/token) | 缺失 | 质量-成本 2D | 无 |
| **TokenSpend** (2612.09187) | 任务 resolve 概率（oracle 选择率） | 纯货币($/token) | 缺失 | 质量-成本 2D | 无 |
| **AdaptRouter** (2611.30162) | native quality q∈[0,1]（accuracy） | 双轨(开权重=算力参数×token / API=$) | 独立(仅测量，未进目标) | 质量-成本 2D | 无 |
| **ARoute** (2611.13209) | 任务正确率（0/1，task evaluator） | 纯货币($/token) | 独立(batch time，仅测量) | 质量-成本-延迟 3D | 无 |
| **CarbonRouter** (2610.35230) | 预测质量 Q∈[0,1]（β_Q=0.85 约束） | 能耗/碳(CO2e=kWh×碳强度) | 独立(TTFT 约束+报告) | 质量-碳-延迟 3D | ✅开源 |

## 五、端边云系统/基础设施（⚠️ 非模型级路由，降级为参考）

| 论文 | 说明 | 质量 | 成本 | 延迟 |
|---|---|---|---|---|
| **CacheBridge** (2609.00891) | KV 迁移（模型切换基础设施） | retention% | mapper 内存 MiB（非$） | TTFT |
| **Unified AI Gateway** (2609.06940) | 端边云定义框架（仿真，无实现） | fidelity/SLO（约束项） | **复合：含 RTT/传输时延（延迟并入成本）** | TTFT（又单报，与成本重叠） |
| **Floe** (2602.14302) | 联邦特化 + logit 融合（非选型） | BBH accuracy | 未定义货币（内存/算力/能耗/通信+计算延迟，含训练侧延迟成分） | 训练/生成延迟 |
| **HyCoInfer** (2611.22086) | 同模型异构加速器调度 | 下游 accuracy | 未定义（仅能耗） | TTFT/TPOT/SLO |
| **DS-Net** (2610.23949) | 端-云视觉 DNN 切分（非 LLM） | Top-1/mAP | 传输 KB+带宽+内存 | 端到端 ms |
| **TokenRouter** (2610.12242) | token 级 serving 系统（延迟批调度，非模型级路由） | cost-quality frontier（吞吐） | 未定义(吞吐 token/s) | 独立(TTFT/端到端) |
| **SHADOWPREFILL** (2611.13176) | KV/prefix 预填基础设施（给路由选定模型预热，非选模型） | 路由 accuracy | 纯货币($/token，cached=10%) | 独立(TTFT/TPOT SLO) |

## 六、评测/审计基准

| 论文 | 说明 |
|---|---|
| **RouteabilityBench** (2611.34825) · NeurIPS'26 | 路由可行性审计（headroom/tied-best/gap-closure），质量为主、成本=参数代理、延迟缺 |
| **RouterBench** (2403.12031) | 首个多 LLM 路由基准（405k 推理结果），规范化质量-成本 2D，延迟缺 |
| **TwinRouterBench** (2605.18859) | agentic step 级路由基准（static+dynamic 双轨），质量-成本 2D，延迟缺 |
| **LLMRouterBench** (2601.07206) | 大规模基准（400K+ 实例/21 数据集/33 模型），质量-成本 2D，延迟可扩（latency-aware analysis） |
| **CodeRouteBench** (2612.10245) | coding 助手路由基准（质量约束下选最低成本模型），质量-成本 2D，延迟缺 |
| **MARC** (2611.20417) | 部署承诺审计（RouterBench 违约率/serving cost），质量-成本 2D，延迟缺 |

## 核心结论（三列口径总结）

1. **成本=纯货币/算力/能耗、且延迟独立轴的「干净三维」**：ConsRoute（计算量成本+端到端 ms）、HybridInfer（USD+ms）、ProgRouter（能耗 J+执行时间 s）。本批 27 篇的真三维候选：SHADOWPREFILL（质量-成本-延迟，⚠️系统降级）、ARoute（质量-成本-延迟，延迟仅测量）、CarbonRouter（质量-碳-延迟，TTFT 约束）、LLMRouterBench（质量-成本，延迟仅测量可扩）——注意后者延迟多为「仅测量/约束」而非进优化目标。
2. **UAG 降级 + 本批两篇成本含延迟**：UAG、Hybrid-LLM（§2 定义列 latency）、Self-REF（§6 cost=GPU hours+latency）三篇的「成本」轴都混入延迟成分，不是干净三维，作 3D 前须先拆。
3. **Hera**：Table 分列 Cost($)/Time(s)（实际分离），但 §6.2 有一句「cost includes … latency」行文含糊，需标注。
4. **其余级联/RL/agent 多步/工业/理论/审计论文成本=货币/算力/能耗（不含延迟）、延迟缺失**（本批 27 篇中 16 篇延迟=C），只能作「质量-成本」二维基线；两条前沿都需在 device-router-bench 补测延迟。
5. **「端端=质量-延迟」显式帕累托无任何论文直接提供**（端端是质量-延迟-成本的真子集，属创新、非差异化）。
6. 代码：可跑已核实（Pro-Router、RouteWeaver、GraphPlanner、RouteFM）；官方仓库链接见于论文但未核实可跑（MoA、RouterDC、BABR、TokenRouter、CarbonRouter、CodeRouteBench、RouterBench、TwinRouterBench、LLMRouterBench）；其余无公开代码（复现需按公式自实现）。

> 完整口径辨析见 `成本延迟口径辨析.md`。
