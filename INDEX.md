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
| **BABR** (2612.02027) | 12-01 · AAAI'27 | 正确率（MMLU exact option-letter / HotpotQA exact match，二值） | 轨迹成本=累计模型调用+人工 deferral（A10 等值 GPU-seconds，云端 $ 换算） | 缺失（仅 intro 一句） | 轨迹成本-自动化覆盖率（质量作约束） | ✅官方 | [notes](notes/2612.02027-BABR.md) |

## 二、Agent 多步路由（step 级，多为质量-成本）

| 论文 | 日期·会议 | 质量定义 | 成本定义 | 延迟定义 | 帕累托 | 代码 |
|---|---|---|---|---|---|---|
| **GraphPlanner** (2604.23626) | 04-26 · ICLR'26 | task utility（acc/pass@1/CEM） | 货币 token×单价 $ | 未定义 | 质量-成本 2D | ✅(需NIM key) |
| **RouteWeaver** (2610.19705) | 10-14 | r_task∈{1,0,−1}→accuracy | 货币 token×固定参考价 $ | 未定义 | 质量-成本 2D | ✅官方 |
| **RIVET** (2610.23239) | 10-16 | 任务成功/accuracy/EM | API token 价格 $ | 未定义 | 质量-成本 2D | 无 |
| **Handoff Curves** (2610.15993) | 10-11 | 二值任务成功 | 账单 $（provider bills） | 未定义（step=回合索引） | 质量-成本 2D | 无 |
| **CERA-MoA** (2609.18779) | 09-16 | r_base∈[0,1]（判等/通过率） | 效率=Avg.Tokens+激活 agent 数 | 仅路由开销 11.87ms | 质量-效率 2D | 无 |
| **CoordRoute** (2611.34161) | 11-25 | satisfaction∈[0,1]（LLM-judge） | FLOPs（含路由/监控） | 明确正交（组件计时） | 满足度-算力 2D（⚠️纯云端服务集群，非 agent 多步） | 无 |

## 三、理论（上限 + 成本口径形式化/方法论）

| 论文 | 质量定义 | 成本定义 | 延迟 | 帕累托 | 代码 | 笔记 |
|---|---|---|---|---|---|---|
| **When Does Combining…** (2606.27288) | accuracy ≤ 1−β（共失败率上限） | dollars-per-correct（OpenRouter metered） | **未讨论** | 质量-成本(美元)，延迟缺 | 有脚本无URL | [notes](notes/2606.27288-When-Does-Combining.md) |
| **Three Types** (2612.07500) | q_ij∈[0,1] 响应质量（LLMRouterBench 分） | 货币($) 或 估算能耗(J，归一化) | **缺失**（仅报 router decision-time ms） | 质量-成本 2D（MCR/ICR/ACR 三口径） | 无 | [notes](notes/2612.07500-Three-Types.md) |
| **Smart Model Routing** (2611.15911) | q_i(x)∈[0,1]（偏好分/exact-match/rubric，抽象） | 纯货币 $/token（三档价） | **缺失**（仅 qualitative） | 成本-质量 2D | 无 | [notes](notes/2611.15911-Smart-Routing.md) |

## 四、工业范式

| 论文 | 质量定义 | 成本定义 | 延迟 | 帕累托 | 代码 | 笔记 |
|---|---|---|---|---|---|---|
| **RSI-Router** (2609.34712) | 成功率/reward | USD（官方价 + 小模型 1:30） | 未定义 | 质量-成本 2D | 无 | [notes](notes/2609.34712-RSI-Router.md) |
| **RouteFM** (2609.37362) | realized quality∈[0,1] | 情节内归一化相对成本 | 未定义 | 质量-相对成本 2D | ✅可跑 | [notes](notes/2609.37362-RouteFM.md) |
| **Ballad** (2611.17241) | 任务目标 f_P（arm=上尾分位 q_p(ℓ)） | 纯货币 USD/token（**不进目标**） | **缺失** | 质量-成本 2D（报告） | 无 | [notes](notes/2611.17241-Ballad.md) |
| **ADP-HT** (2611.05835) | solve∈{0,1}（停机前解决任务数） | 纯货币 $/token（Eq.1 ρ_in·ℓ_in+ρ_out·ℓ_out） | **缺失** | 预算约束最大化解决数 | 无 | [notes](notes/2611.05835-ADP-HT.md) |

## 五、端边云系统/基础设施（⚠️ 非模型级路由，降级为参考）

| 论文 | 说明 | 质量 | 成本 | 延迟 |
|---|---|---|---|---|
| **CacheBridge** (2609.00891) | KV 迁移（模型切换基础设施） | retention% | mapper 内存 MiB（非$） | TTFT |
| **Unified AI Gateway** (2609.06940) | 端边云定义框架（仿真，无实现） | fidelity/SLO（约束项） | **复合：含 RTT/传输时延（延迟并入成本）** | TTFT（又单报，与成本重叠） |
| **Floe** (2602.14302) | 联邦特化 + logit 融合（非选型） | BBH accuracy | 未定义货币（内存/算力/能耗/通信+计算延迟，含训练侧延迟成分） | 训练/生成延迟 |
| **HyCoInfer** (2611.22086) | 同模型异构加速器调度 | 下游 accuracy | 未定义（仅能耗） | TTFT/TPOT/SLO |
| **DS-Net** (2610.23949) | 端-云视觉 DNN 切分（非 LLM） | Top-1/mAP | 传输 KB+带宽+内存 | 端到端 ms |

## 六、评测/审计基准

| 论文 | 说明 |
|---|---|
| **RouteabilityBench** (2611.34825) · NeurIPS'26 | 路由可行性审计（headroom/tied-best/gap-closure），质量为主、成本=参数代理、延迟缺 |
| **CodeRouteBench** (2612.10245) | 质量约束成本最优路由基准：quality=二值 acceptability（可替代参考模型），cost=$/token，AIQ=成本-质量前沿归一化面积，延迟缺 |

## 核心结论（三列口径总结）

1. **成本=纯货币/算力/能耗、且延迟独立轴的「干净三维」只有**：ConsRoute（计算量成本+端到端 ms）、HybridInfer（USD+ms）、ProgRouter（能耗 J+执行时间 s）。
2. **UAG 降级**：其「成本」定义**已包含 RTT/传输时延**（延迟并入成本），不是干净三维，只作定义参照且需自己拆延迟。
3. **Hera**：Table 分列 Cost($)/Time(s)（实际分离），但 §6.2 有一句「cost includes … latency」行文含糊，需标注。
4. **其余级联/RL/agent 多步/工业论文（10 篇）成本=货币/算力（不含延迟）、延迟缺失**，只能作「质量-成本」二维基线；两条前沿都需在 device-router-bench 补测延迟。
5. **「端端=质量-延迟」显式帕累托无任何论文直接提供**（端端是质量-延迟-成本的真子集，属创新、非差异化）。
6. 代码可跑：Pro-Router、RouteWeaver、GraphPlanner、RouteFM；其余无公开代码（复现需按公式自实现）。
7. **批次2 六篇（2611.05835 ADP-HT / 2611.15911 Smart-Routing / 2611.17241 Ballad / 2612.02027 BABR / 2612.07500 Three-Types / 2612.10245 CodeRouteBench）成本=纯货币($/token) 或 算力(GPU-seconds)/能耗(J)，延迟全部缺失**（Ballad 成本甚至不进目标、仅作报告），再次坐实「延迟是文献分水岭」——只能作「质量-成本」二维基线。

> 完整口径辨析见 `成本延迟口径辨析.md`。

| **PBShareRouter** (2612.18560) | 12-11 | 平均响应质量（benchmark 归一化）+ 默认相对增益 | 货币 $（premium charge，dataset 记录成本） | 未定义 | 质量-预算 2D | 无 | [notes](notes/2612.18560-PBShareRouter.md) |
| **TokenSpend** (2612.09187) | 12-05 | 任务 resolve 概率（二值 S∈{0,1}） | 货币 $/token（π_i/π_o 单价，Haiku 4.5 价） | 未定义 | 质量-成本 2D | 无 | [notes](notes/2612.09187-TokenSpend.md) |
| **PISA** (2611.10193) | 11-06 · WWW'27 | 正确概率（X_m∈{0,1}，macro-avg） | 推理成本（benchmark 记录，归一化[0,1]） | 未定义 | 质量-成本 2D（HV 前沿） | 无 | [notes](notes/2611.10193-PISA.md) |
| **Relay-Router** (2612.10269) | 12-07 | 任务 pass rate（Pass(ξ)） | 货币 $/token（prefix-cache 四档计费） | 未定义 | 质量-成本 2D（pass 约束） | 无 | [notes](notes/2612.10269-Relay-Router.md) |