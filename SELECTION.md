# 模型路由算法选型（SELECTION）

> 目的：从 `notes/` 125 篇精读 + `INDEX.md` + `成本延迟口径辨析.md` 中，选出值得在 DeviceRouterBench 上实现为帕累托评测基线的**模型路由算法**（以 step-level 模型/端点选择为核心），并排出实现工单。本轮只选型 + 排工单，不写实现代码。
>
> 依据守则：AGENTS.md 红线（精确到原文、成本口径判明、延迟三选一、诚实标注代码状态）。每行口径均可回 recipe 到 `notes/<id>.md` 与 `INDEX.md`。
>
> **2026-12-22 修订（lead，依据 `SELECTION_RATIONALE.md`）**：原 P0 的 8 个算法经复核为 **5 个端边云直接可比**（ConsRoute、Hybrid-LLM、Hera、PACE、BABR）＋**3 个纯云端仅算法范式借用**（RouterDC、ADP-HT、RouteWeaver，降 P1、评测时单独分组）。原 P0/P1 标注以本节为准；已实现的代码不推翻，只改评测定位。

## 一、入选标准（5 条，每条可复查）

1. **可比性**：路由决策单元是「per-step / per-query 选模型/端点」，与 edge-router（端边云、质量-成本-延迟可配置）或 AgentRouter（端端、质量-延迟）的评测口径可比；纯质量-成本的算法在 DeviceRouterBench 上以「每步 seconds/成本 token」补延迟轴后可比。
2. **范式覆盖**：学习式 router、cascade/阈值、预算/在线 bandit、RL、LTR/排序、agent 多步状态感知、latency-aware 各至少一个代表，不重复堆同质方法。
3. **可实现性**：输入信号限于 DeviceRouterBench 现有 step 数据（query/历史、候选 endpoint、每步 seconds、token 数、成功/失败标签）；需 hidden states / logprobs 的显式标出难度。
4. **官方代码可得性**：`notes` 标注有官方代码且可运行的标「接入官方实现」，否则标「论文复现」。
5. **工作量分级**：低/中/高；P0（本轮必须）/ P1（可选）/ P2（候补）。

## 二、P0 入选清单（2026-12-21 原 9 个；2026-12-22 修订：P0=5、P1=3，见 SELECTION_RATIONALE.md）

> 列含义：范式（决策单元）；质量/成本/延迟口径来自 notes 逐字结论；「为何入选」给出可比性/范式/可实现性/代码依据。

| 算法 | arXiv 编号+链接 | 范式 | 质量口径 | 成本口径 | 延迟口径 | 为何入选 | 官方代码状态 | 难度 | P0/P1 |
|---|---|---|---|---|---|---|---|---|---|
| **RouteLLM** | [2406.18665](https://arxiv.org/abs/2406.18665) | LTR/排序（偏好数据练胜率预测 `P_θ(win_s|q)` + 成本阈值 α，Eq1/2）+ 学习式 router | 响应质量 r(·)（MMLU 正确率 / 1–10 评分）+ PGR（Eq6） | 纯货币 $/token（Eq4 强模型调用% proxy + 附录 D 折算 $/百万 token） | 缺失（未定义，仅叙述提及） | LTR/排序与学习式 router 双范式奠基代表；决策单元=query→强/弱二选一，与 edge-router/AgentRouter「每 query 选 endpoint」口径一致；官方代码（lm-sys/RouteLLM）可直接接入 | ✅官方（lm-sys/RouteLLM；notes 标未实测=待核实） | 中 | **P0** |
| **RouterDC** | [2409.19886](https://arxiv.org/abs/2409.19886) | 学习式 router（双对比学习：样本-LLM 对比 + 样本-样本对比，Eq4/5/6；embedding→余弦→softmax→argmax） | 监督式 testing accuracy（score Eq1/2） | 未明确定义（附录 I `c_i^(t)` 取自 RouterBench，量纲未给） | 独立轴（总推理时间 Time(m) 报告列，非 per-query） | 学习式单模型 router 范式最简代表：只调一次 LLM、输入仅 query embedding，DeviceRouterBench query 直接供；成本口径论文缺 → 用 bench token/成本补 | 官方仓库存在（shuhao02/RouterDC；待核实） | 中 | **P1**（仅范式借用） |
| **Hybrid-LLM** | [2404.14618](https://arxiv.org/abs/2404.14618) | cascade/阈值（查询难度路由 edge-cloud：DeBERTa 编码器预测 `Pr[H(x)≥0]`，可调阈值分「easy→小模型/其余→大模型」§3/§4.5） | BART score q(z) + quality gap H(x)（§3） | 效率代理（cost advantage=路由到小模型占比，无量纲，§2.3；非货币） | 缺失（未定义；§4.4 仅证 router 开销可忽略） | cascade/阈值 + 端边云「查询难度 + 可调质量阈值」路由的原型（edge-router「可配置阈值旋钮」；门槛低、BERT router + 单阈值实现简单）；无代码 → 论文复现 | 无公开代码 → 论文复现 | 低 | **P0** |
| **ADP-HT** | [2611.05835](https://arxiv.org/abs/2611.05835) | 预算/在线 bandit（contextual bandit 学 solve 概率 + K-bit 分位数尾成本估计 + shadow price 按剩余预算调惩罚，Eq5/6/8–11） | solve indicator r_s∈{0,1}（Eq5/6），目标=停机前解决数（Eq3） | 纯货币 $/token（Eq1），预算 B 固定 | 缺失（全文 0 命中 latency） | 预算/在线 bandit 范式代表，显式「预算约束」形式化（对口 mapping.md 缺口①）；输入仅任务难度 + token 成本 + solve 标签，DeviceRouterBench 直接供；纯 Python bandit 离线拟合可复现 | 无公开代码 → 论文复现 | 中 | **P1**（仅范式借用） |
| **Hera** | [2605.24598](https://arxiv.org/abs/2605.24598) | RL + agent 多步（step-level device-cloud：IL 冷启动 + cost-aware RL + state grouping，ε 控 success vs cloud-cost） | 任务成功率（average task success rate；RL 侧 trajectory return） | 云调用次数（RL）/ 云 API 费用 $（评测 Table1） | 独立报告（端到端轨迹 Time(s)，不进目标） | RL 范式 + agent 多步 step-level 设备-云路由双覆盖；survey T1「最接近 AgentRouter 场景的多步直接 RL」；决策单元=每步选设备/云 endpoint，与 DeviceRouterBench step 数据天然对齐；无代码 → 论文复现（高工作量） | 无公开代码 → 论文复现 | 高 | **P0** |
| **RouteWeaver** | [2610.19705](https://arxiv.org/abs/2610.19705) | agent 多步状态感知（单策略先选模式 single/multi/agentic，再 step 级选 Worker；COMET-GRPO） | r_task∈{1,0,-1}→accuracy（5 领域平均 61.4%） | 货币 token×固定参考价 $（排除 router，Table7） | 缺失（latency/wall-clock 零出现） | agent 多步状态感知范式代表 + 官方代码可跑（Apache-2.0）；模式选择+step 级「Worker 池」可映射设备/云端点；「接入官方实现」（训练需 GPU，策略推理可剥离参考） | ✅官方可跑（LaughKing/RouteWeaver，Apache-2.0；6 Worker 需本地 A100 或 OpenRouter API） | 高 | **P1**（仅范式借用） |
| **PACE** | [2609.10372](https://arxiv.org/abs/2609.10372) | latency-aware（PTFR 感知延迟为显式 QoE 主目标，质量+成本约束，三级级联 cache/检索/LLM + filler 控制，§III-A 式(4)） | LLM-as-judge 答案质量 + cache error rate + filler–answer conflict rate（§IV-C） | 纯货币 $/token（约束项，§IV-C） | (A) 独立轴且为主目标（PTFR Eq1、PL Eq2；质量-延迟-成本 trade-off Eq4） | latency-aware 范式代表，延迟=第一性目标轴且成本不含延迟（INDEX 核心结论 2 的实证）；端边云三级级联可映射 edge-router；无代码 → 论文复现（filler 控制可裁剪） | 无公开仓库 → 论文复现 | 中 | **P0** |
| **ConsRoute** | [2603.21237](https://arxiv.org/abs/2603.21237) | 端边云 3D（一致性感知阈值路由：DLM 隐状态→MLP 预测一致性→K-means 分簇选 (τ1,τ2)→贝叶斯优化最大化 λ1·Acc−λ2·Latency−λ3·Cost） | Acc(π)=average correctness（exact match / LLM judge） | 算力（激活参数×生成 token，非$） | (A) 独立轴（端到端 ms，含计算+通信） | 质量-成本-延迟三维齐全、端边云三层、与 edge-router 完全对齐（可比性最强）；MLP+阈值+BO 纯离线可复现；需 DLM prefill 最后 token 隐状态作 query 表示（标难度）；无代码 → 论文复现 | 无公开代码 → 论文复现 | 中（需 hidden states） | **P0** |
| **BABR** | [2612.02027](https://arxiv.org/abs/2612.02027) | cascade/多阶段（commit/continue/defer-human 轨迹成本最小化 + selective-risk ≤α 与 automation-coverage ≥κ 联合约束 + 有限样本证书，Boundary-Adaptive Bellman Routing） | 正确率（MMLU exact match / HotpotQA normalized EM）；约束=selective risk + automation coverage | 轨迹成本（A10 等值 GPU-seconds；云端 $ 按 r_A10=0.203$/h 换算） | 缺失（仅 intro 一句） | 多阶段级联 + 有限样本部署证书，端边云「本地+云+人工」级联拓扑；官方代码 → 接入官方实现；成本=GPU-seconds 需 DeviceRouterBench 换算（GPU-hours/endpoint 规格） | ✅官方（XLIAaron/BABR，仓库存在；未实测可运行） | 中 | **P0** |

## 三、P1（可选）/ P2（候补）

> 同范式已由 P0 覆盖、或需重训练/信集偏重、或延迟缺失纯云端，后续由 lead 按需触发。

| 算法 | arXiv | 范式 | 一句话理由 | 优先级 |
|---|---|---|---|---|
| **FrugalGPT** | [2305.05176](https://arxiv.org/abs/2305.05176) | cascade/阈值（打分函数 g + 阈值 τ 顺序级联） | cascade 奠基 T0；但「LLM judge + 打分函数」训练信号重、无代码，且纯云端（已由 Hybrid-LLM 覆盖 cascade 范式） | P1 |
| **RLCascadeRouter** | [2608.15817](https://arxiv.org/abs/2608.15817) | RL cascade（MDP 停/选，PPO 直优，无质量估计器） | RL 范式（质量估计器免）；纯云端多模型、无代码、成本单位未定义（已由 Hera 覆盖 RL+step 级） | P1 |
| **NeuralUCB** | [2603.30035](https://arxiv.org/abs/2603.30035) | 在线 bandit（contextual NeuralUCB + gating） | 在线 bandit 最简代表；纯云端 RouterBench、无代码（已由 ADP-HT 覆盖带宽 bandit） | P1 |
| **Ballad** | [2611.17241](https://arxiv.org/abs/2611.17241) | 在线 bandit（极值目标 + DAG 谱系信用传播） | AHD 场景信用传播，对口 xrouter-bandit self_credit；场景非服务路由、无代码 | P1 |
| **CoSTA** | [2612.15189](https://arxiv.org/abs/2612.15189) | agent 多步状态感知（LoRA 微调四档 tier router，历史上下文） | 历史上下文进 router 输入的标准证据 + CARS 指标；需企业数据微调、无官方代码（仅 HF 数据/checkpoint）、延迟完全缺失 | P1 |
| **RIVET** | [2610.23239](https://arxiv.org/abs/2610.23239) | agent 多步（response-informed 价值估计，pre-call 选择） | step 级纯选择、最贴合 AgentRouter 每步选模型；无代码，团队 mapping.md 已标注「已吸收」 | P1 |
| **Relay-Router** | [2612.10269](https://arxiv.org/abs/2612.10269) | agentic 强/弱接力（offline 配对 + 两段 relay） | prefix-cache 四档计费 + 强/弱接力；无代码（承诺未发布）、纯云端 | P2 |
| **PISA** | [2611.10193](https://arxiv.org/abs/2611.10193) | 集成路由 + hypervolume（λ 条件化单模型/集成选择） | 集成非单端点选择、无代码；hypervolume/AIQ 口径可作评测度量复用 | P2 |
| **EquiRouter (Degenerate-Converge)** | [2602.03478](https://arxiv.org/abs/2602.03478) | LTR/排序（成本感知排序 CARO） | 强模型过度选择诊断 + 成本感知排序；✅官方代码；与 RouteLLM LTR 同范式 | P2 |
| **Pro-Router** | [2608.28726](https://arxiv.org/abs/2608.28726) | 边缘-云 token-aware verifier（logprobs 四特征→sigmoid 置信） | ✅可跑但需 per-token logprobs + 成本轴缺位 + verifier 权重只训于 Qwen2.5-VL-7B 不可迁移 | P2 |
| **Timeout-Cascades** | [2611.24324](https://arxiv.org/abs/2611.24324) | 超时级联 + 难度路由（cost–latency knob） | 超时作成本-延迟旋钮、延迟独立第三轴；无代码、单对模型单 benchmark | P2 |
| **R2V** | [2605.16604](https://arxiv.org/abs/2605.16604) | 步级 SLM→LLM 升级（过程验证器 + 校准路由器） | 步级升级路由最简单形态；有代码（待核实）；同 Hera 的 step 级升级范式 | P2 |

## 四、看过但不入选（简短理由）

> 只列「模型/服务路由相关但被排除」的代表；纯 benchmark/审计/系统类按索引分类一并归组。完整逐篇口径见 `INDEX.md` 与 `成本延迟口径辨析.md`。

### 4.1 纯 benchmark / 审计（非算法，排除）
- RouterWorld [2610.26511]：latency-aware 路由**基准**，非可复用模型选择算法（但其「质量×延迟、去货币成本」是端端口径基准，保留到评测层用）。
- RouterBench [2403.12031]、LLMRouterBench [2601.07206]、TwinRouterBench [2605.18859]、CodeRouteBench [2612.10245]：评测基准/数据。
- Dynamic-Routers [2610.02762]、Eval-Escalation [2610.07354]、AgentOrch [2610.33375]、Who-Pays [2610.23249]：评测方法学。
- Routing-Meta-Leak [2610.09981]、Audit-Escalation [2610.21270]、RouteLeak/Contention-Leakage [2612.23842]、CascadeLedger [2610.20668]、MARC [2611.20417]、RouteabilityBench [2611.34825]、VidRouteBench [2611.28099]：隐私/升级/门禁/账本审计（非模型选择算法）。
- Pyramid-MoA [2602.19509]：回顾性聚合实证，非路由。

### 4.2 系统/基础设施（非模型级路由，降级）
- Floe、Memento-Skills、CacheBridge、Unified AI Gateway、HoneyRoute、RaReCache、TokenRouter、Vesta、Jev-LiteMAS、KV-Residency、DS-Net、NIOCIS、Mining-DesignSpace、EMMA、Routed-CL、TRIAGE、TraceRouter++、Fed-MoE、ZeroRAG、Actions-EARN、RADE、SHADOWPREFILL、HyCoInfer、MapFlow、Edge-Device-6G、ARGUS、CoolFill、Workload-Router-Pool、MSAO、MORES：均为联邦/KV 迁移/调度/缓存/安全/多智能体工作流基础设施，非「选模型/端点」算法（详见 INDEX 六、七节 ⚠️ 降级标注）。

### 4.3 多模型聚合（非路由/非单端点选择）
- MoA [2406.04692]（多层 proposal+aggregator 聚合，非路由）、CERA-MoA [2609.18779]（单轮 MoA 聚合、需骨干中间层隐藏态、无代码）、路线一致排除。

### 4.4 理论/方法论（非直接可实现的端点选择算法）
- When-Does-Combining [2606.27288]（β 上限）、Three-Types [2612.07500]（MCR/ICR/ACR 分类）、Smart-Routing [2611.15911]（阈值结构分析）、User-Retrials [2602.02061]、Knowing-When [2608.24087]（贝叶斯最优停止）、WISERouter [2607.23765]（预算 regret 理论）、Truthful-Payment [2610.19316]（机制设计）、E2D-PMSide [2610.19804]、CIRCE [2610.41089]、TalentRL [2610.41143]、Strong-Reasoners [2611.04098]（routing oracle 测量）、AIM [2611.08950]、Islands-of-Stability [2611.37236]、Routing-Auctions [2612.08681]（供给侧定价）、Dynamic-Routing-Admit [2612.25237]（新模型准入门禁）、Why-LLM-Routing-Is-Hard [2612.26120]（统计边界）、Feasibility-Condition [2611.05394]（position paper）。

### 4.5 云端同质「质量-成本」路由（延迟缺失、非端边云，或已由 P0/P1 同范式代表覆盖）
- MixLLM [2502.18482]、Self-REF [2410.13284]（**需 logprobs/置信 token**）、HybridInfer [2609.30270]（代码 404）、RSI-Router [2609.34712]、UCCI [2605.18796]（成本=H100 延迟，非纯货币）、RLM-Cascade [2606.22840]、Signed-Rescue [2609.07786]（成本=实测延迟，非纯货币）、RouteFM [2609.37362]、Planner-as-Router [2609.32917]、MedRouter [2609.33119]、FlexRouter [2609.38585]、CreateScore [2610.02972]、Whose-turn [2610.19292]、COMPASS [2610.27822]、CarbonRouter [2610.35230]（碳成本，非货币）、Route-Before [2611.07534]、ARoute [2611.13209]、AdaptRouter [2611.30162]、CoordRoute [2611.34161]、TokenSpend [2612.09187]、MoER [2612.18311]、PBShareRouter [2612.18560]、CascadeRec [2611.08566]、ADAPT [2611.25754]、Carbon-Aware-Multi-Tier [2612.19040]（碳成本）、VoI-Cascade [2612.21516]、BudgetMem [2602.06025]、Delegent [2611.33098]、Partial-Routing [2611.33402]、MASA [2611.40631]、GraphPlanner [2604.23626]、EvoRouter [2610.35690]、SynAct [2610.12651]、Handoff-Curves [2610.15993]、Structure-Aware-Uncertainty [2612.22031]：或纯云端无设备拓扑、或延迟缺失/成本=延迟、或需真机/hidden states/logprobs 信号过重，本轮先不入选。

## 五、实现约定（写进每张实现工单正文，后续实现统一照此）

- 代码放本仓 `implementations/<算法slug>/`，独立目录、不碰别人文件；**不要改 `INDEX.md` / `成本延迟口径辨析.md` / `README.md` 等共享汇总**（由 lead 统一更新）。
- 纯 Python 可测试包：不依赖网络 / 真机 / 外部付费 API；输入是「观测 + 候选 endpoint 列表」，输出「选中的 endpoint（或排序）」；训练/拟合离线、可复现。
- 自带 pytest 单测。

## 六、本轮建立的实现工单（P0，每个算法一张）

见各 issue 正文。PR 提交时回填 issue 编号清单。

| # | 算法 | issue |
|---|---|---|
| 1 | RouteLLM（2406.18665） | [#42](https://github.com/meijamke/baseline-papers/issues/42) |
| 2 | RouterDC（2409.19886） | [#43](https://github.com/meijamke/baseline-papers/issues/43) |
| 3 | Hybrid-LLM（2404.14618） | [#44](https://github.com/meijamke/baseline-papers/issues/44) |
| 4 | ADP-HT（2611.05835） | [#45](https://github.com/meijamke/baseline-papers/issues/45) |
| 5 | Hera（2605.24598） | [#46](https://github.com/meijamke/baseline-papers/issues/46) |
| 6 | RouteWeaver（2610.19705） | [#47](https://github.com/meijamke/baseline-papers/issues/47) |
| 7 | PACE（2609.10372） | [#48](https://github.com/meijamke/baseline-papers/issues/48) |
| 8 | ConsRoute（2603.21237） | [#49](https://github.com/meijamke/baseline-papers/issues/49) |
| 9 | BABR（2612.02027） | [#50](https://github.com/meijamke/baseline-papers/issues/50) |

## 七、lead 去重决定（2026-12-21）

- **RouteLLM（#42）** 与 `meijamke/baseline-repos#6`（官方库 lm-sys/RouteLLM）重复 → 由 baseline-repos 侧接入官方实现，本仓 #42 关闭，不重复实现。
- 本仓实际触发的 P0 实现工单：#43~#50（8 个：RouterDC / Hybrid-LLM / ADP-HT / Hera / RouteWeaver / PACE / ConsRoute / BABR）。
