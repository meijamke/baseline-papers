# 最近半年模型路由 · 最出名论文 TOP 榜（2026-12-16）

> 来源：本轮 `web_fetch` 直连 arXiv export API（`all:"model routing"` + `all:"LLM routing"`）；引用数来自子代理用 OpenAlex API 抓取的 `cited_by_count`（2026-12-16）；并交叉引用团队清单 `agent-router/docs/模型路由·2026最新论文清单.md`。
> 标注：`[本轮核实]`=本轮 arXiv/OpenAlex 实际抓到；`[团队清单]`=来自团队既有清单（本轮未重抓）。

## 分档总览

| 档 | 定位 | 代表 |
|---|---|---|
| T0 | 奠基性工作（非近半年，但被所有新作当 baseline，按引用数排序） | FrugalGPT、RouteLLM、MoA、Hybrid LLM、RouterBench、RouterDC、Self-REF |
| T1 | 2026 上半年奠基 + 团队"必读"（最出名、被大量复现） | RLCascadeRouter、β 上限、CacheBridge、Hera、TwinRouterBench、LLMRouterBench |
| T2 | 2026-10~12 最新（本轮联网核实，含官方实现最多） | TokenRouter、MoER、CoSTA、Relay-Router、CodeRouteBench、BABR、Three Types、Routeability、SHADOWPREFILL、PISA、Ballad 等 |

---

## T0 · 奠基性工作（按 OpenAlex 引用数降序）

| # | 论文 | arXiv/会议 | 引用 | 核心 | 实现 |
|---|---|---|---|---|---|
| 1 | **FrugalGPT** (Stanford, 2023) | [2305.05176](https://arxiv.org/abs/2305.05176) | **1742** | LLM 级联（cascade）+ 阈值置信度 + LLM judge，最高 98% 降本匹配 GPT-4 质量 | 未核实 |
| 2 | **RouteLLM** (LMSYS, 2024) | [2406.18665](https://arxiv.org/abs/2406.18665) · ICLR 2025（待复核） | **994** | 偏好数据 + 数据增强训练强/弱模型二选一路由器（矩阵分解/BERT/加权），成本阈值出成本-质量曲线 | [lm-sys/RouteLLM](https://github.com/lm-sys/RouteLLM)（5,780★） |
| 3 | **MoA** (Together AI, 2024) | [2406.04692](https://arxiv.org/abs/2406.04692) · ICLR 2025 | **767** | 多层 proposal+aggregator 聚合开源模型，AlpacaEval 超 GPT-4o | [togethercomputer/MoA](https://github.com/togethercomputer/MoA)（3,003★） |
| 4 | **Hybrid LLM** (Microsoft, 2024) | [2404.14618](https://arxiv.org/abs/2404.14618) · ICLR 2024 | **729** | 边缘小模型 + 云大模型，**查询难度 + 可调质量阈值**路由，少调大模型 40% | 未核实 |
| 5 | **RouterBench** (Martian/Berkeley, 2024) | [2403.12031](https://arxiv.org/abs/2403.12031) | **453** | 首个标准路由评测框架 + 40.5 万条推理数据 | [withmartian/routerbench](https://github.com/withmartian/routerbench) |
| 6 | **RouterDC** (HKUST 等, 2024) | [2409.19886](https://arxiv.org/abs/2409.19886) · NeurIPS 2024 | **232** | 双对比学习（样本级+模型级）训练查询路由器 | [shuhao02/RouterDC](https://github.com/shuhao02/RouterDC) |
| 7 | **Self-REF** (IBM 等, 2024) | [2410.13284](https://arxiv.org/abs/2410.13284) | **98** | 置信度 token（非口头置信度）作为路由/拒答信号 | 未核实 |

---

## T1 · 2026 上半年最出名（团队"必读/高影响力"，被大量复现）

> 编号/日期沿用团队清单，本轮未逐条重抓。

| 论文 | 编号 | 核心 | 为什么出名 |
|---|---|---|---|
| **RLCascadeRouter**: Quality-Estimator-Free Cascade Routing via RL | [2608.15817](https://arxiv.org/abs/2608.15817) | 级联=MDP（停/选模型），轨迹回报直优性能-成本，**不建质量估计器**，新模型免重训 | "从预测难度→RL 直优"的代表，被 COMPASS 等引用为强 baseline |
| **When Does Combining Language Models Help?**（β 上限） | [2606.27288](https://arxiv.org/abs/2606.27288) | **共失败率 β 是路由/投票/融合硬上限**，准确率 ≤ 1−β；67 模型实测 | 给"上限"可测定量定义，训练前即可算最大收益 |
| **CacheBridge**: Efficient Cross-Model KV Transfer | [2609.00891](https://arxiv.org/abs/2609.00891) | 跨模型 KV 传输替代重 prefill，TTFT 降 30–98%，保 ~98–103% 质量 | 对口"切模型代价"，把保守策略的"同设备优先"工程化消解 |
| **Hera**: Device-Cloud Collaborative LLM Agents | [2605.24598](https://arxiv.org/abs/2605.24598) | step-level 设备-云路由：IL 冷启动 + cost-aware RL；92.5% 纯云成功率、仅 46.3% 步用云 | 最接近 AgentRouter 场景的"多步路由直接做 RL"完整配方 |
| **TwinRouterBench**: Static+Live Dynamic Eval for Agentic Routing | [2605.18859](https://arxiv.org/abs/2605.18859) | agentic 长程多模型调用评测基准 | AgentRouter 评测所用基准 |
| **LLMRouterBench** | [2601.07206](https://arxiv.org/abs/2601.07206) | 40 万实例 / 21 数据集 / 33 模型大基准 + 统一框架 | 被 RLCascadeRouter/COMPASS 反复用作评测标准；代码 [ynulihao/LLMRouterBench](https://github.com/ynulihao/LLMRouterBench) |

---

## T2 · 2026-10~12 最新（本轮 arXiv 核实，含官方实现最多）

### T2.1 路由信号 / 新范式

**TokenRouter — Token 级路由系统（NeurIPS 2026）**
- [2610.12242](https://arxiv.org/abs/2610.12242) · 2026-10 · cs.DC · 代码 [thu-nics/TokenRouter](https://github.com/thu-nics/TokenRouter) `[本轮核实]`
- 方法：把路由从查询级下沉到 **token 级**；request-centric programming / model-centric execution 运行时 + delayed-batching；吞吐数学建模推最优超参。
- 结果：解码吞吐比现有系统高 2.01–64.15×，直接推进 serving 的成本-质量帕累托前沿。

**MoER — "Routers Route Routers: MoE 内部路由当外部 LLM 路由器"**
- [2612.18311](https://arxiv.org/abs/2612.18311) · 2026-12-11 · cs.CL `[本轮核实]`
- 方法：用 MoE 内部路由的 **query 级激活模式**当外部路由器信号，替代 text embedding；query 模式选首模型、response 模式决定是否再叫一个。MoER 级联。
- 结果：OOD +1.7~3.4pp；95% 单模型分数下**省 79.8%** 成本。
- 为什么关注：一类全新路由信号（MoE 内部模式）——对你们"n-gram 是特征天花板"（xrouter-bandit）是潜在替代路径。

**CoSTA — Conversation State-Aware Routing for Multi-Turn Assistants**
- [2612.15189](https://arxiv.org/abs/2612.15189) · 2026-12-09 · cs.CL `[本轮核实]`
- 方法：fine-tune 开放权重 router 选四档 tier；输入含历史摘要 + 已用工具名 + 轮数（LoRA）。
- 结果：多轮上下文比"只看最新消息"在 13/15 模型上更准；比未调生产 router 高 16.7pp；提出 **CARS（Cost-Adjusted Routing Score）**。
- 为什么关注：直击"多轮路由里历史上下文才是关键"，CARS 是可复用的成本-质量联合指标。

**Relay-Router — A Model Routing System for Real-World Agents**
- [2612.10269](https://arxiv.org/abs/2612.10269) · 2026-12-07 · cs.AI `[本轮核实]`
- 方法：离线 joint 建模 **prefix-cache 计费 + 用量膨胀**；运行时 4B 判别式 router 两段接力（常规→弱模型；其余→强模型跑 3 步再可选一次 handoff）。
- 结果：TwinRouterBench* 上强模型 pass rate -0.5% 同时**省 ~42% 成本（最高 62%）**，优于 8 个主流基线。

**PISA / PISA-E — Ensemble Routing for Prompt-Adaptive Cost-Aware LLM Inference**
- [2611.10193](https://arxiv.org/abs/2611.10193) · 2026-11-06 · cs.AI `[本轮核实]`
- 方法：soft 聚类成员 + 模型专属预测器估个体能力；PISA-E 联合选集成构成与规模，**推理时调成本-质量偏好不重训**。
- 结果：单模型路由中 **cost-performance hypervolume 最高**；集成质量优先超最强对手 2.09/2.87pp。
- 为什么关注：hypervolume 是画帕累托的标准度量；"λ 条件化输入"对口你们"λ 旋钮"。

### T2.2 成本-质量形式化与评测（对"帕累托前沿"最有用）

**Three Types of Cost-Aware LLM Routing** — ⭐最推荐精读
- [2612.07500](https://arxiv.org/abs/2612.07500) · 2026-12-04 · cs.AI（南京大学）`[本轮核实]`
- 方法：把成本感知路由分成三类——**边际成本路由 MCR / 个体成本路由 ICR / 聚合成本路由 ACR**；统一评测框架 + 三类各自的指标 + 三类问题的等价条件与预测误差影响。
- 为什么关注：**画帕累托前必须先定你在做哪一类**，否则"质量-成本前沿相同"的算法在具体成本目标下差很多——是评测方法论基础。

**CodeRouteBench — Quality-Constrained Benchmark for Cost-Optimal Routing in Coding Assistants**
- [2612.10245](https://arxiv.org/abs/2612.10245) · 2026-12-07 · 代码 [sangfor-ai-infra-research/CodeRouteBench](https://github.com/sangfor-ai-infra-research/CodeRouteBench) `[本轮核实]`
- 方法：2,000 条编码请求，选"质量可替代参考模型的最低成本模型"；14 类 rubric 人工校准（91.7% 一致、κ=0.807）；测 13 种策略。
- 结果：89.2% 请求存在更便宜合格候选；10% 违约预算下最强路由省 46% 参考成本、**AIQ 0.878（AIQ=成本-质量前沿下的归一化面积）**。

**BABR — Trajectory-Cost Optimization for Multi-Stage LLM Routing（AAAI 2027）**
- [2612.02027](https://arxiv.org/abs/2612.02027) · 2026-12-01 · AAAI 2027 · 代码 [XLIAaron/BABR](https://github.com/XLIAaron/BABR) `[本轮核实]`
- 方法：多阶段级联（commit / 换模型 / 转人工）做**有限样本保证下的轨迹成本最小化**；联合 selective-risk + 最小自动化覆盖率约束，带证书。

**Routeability Before Routing（RAP / RouteabilityBench, NeurIPS 2026）**
- [2611.34825](https://arxiv.org/abs/2611.34825) · 2026-11-25 · NeurIPS 2026 `[本轮核实]`
- 方法：**先审计"路由到底可不可能"**（benchmark 里是否有足够"不同题不同模型最优"的特异性）；RAP=可运行 claim 验证包。
- 结果：4 benchmark × 66 LLM，增强 embedding/降维/聚类/更强回归器**并不稳定胜过单最优模型**；收益集中在 portfolio 依赖的 Omni-MATH。
- 为什么关注：直接印证"守弱"纪律——**路由增益必须和 routeability 诊断一起报**。

**Smart Model Routing for Order-of-Magnitude LLM Cost Reduction**
- [2611.15911](https://arxiv.org/abs/2611.15911) · 2026-11-11 · cs.DC/LG `[本轮核实]`
- 方法：正式成本-质量优化框架——**最优阈值策略结构、校准 vs 判别、级联盈亏平衡、价格比/流量偏斜敏感性**；GSM8K 验证；附欠路由/过路由/校准漂移等生产风险清单。

### T2.3 在线/bandit 与预算（对口 xrouter-bandit）

**Ballad — Bandit-Based LLM Routing for Automated Heuristic Discovery**
- [2611.17241](https://arxiv.org/abs/2611.17241) · 2026-11-12 · cs.AI `[本轮核实]`
- 方法：在线 bandit 编排 LLM 池；选"罕见高分"而非稳定均值 + **DAG 血缘信用传播** + 陈旧观测折扣，处理非平稳/纠缠奖励。
- 结果：5 个 NP-hard 问题持平或超越最强单模型，**省 API 成本至多 65.6%**。
- 为什么关注：最近半年最接近 xrouter-bandit 的 bandit 路由，DAG 信用传播 vs 你们 self_credit 可直接对比。

**Pathwise-Budgeted LLM Routing（ADP-HT）— Online Allocation with K-Bit Tail-Cost Learning**
- [2611.05835](https://arxiv.org/abs/2611.05835) · 2026-11-04 · cs.LG `[本轮核实]`
- 方法：固定预算下最大化"停机前解出任务数"；contextual bandit 学成功率 + **K-bit 分位数网格估计响应长度尾部成本**；按剩余预算调成本惩罚（带理论界）。
- 结果：最紧预算下比最强实现基线多解 2 倍 MATH500/GPQA；14 个 RouterBench 预算里 10 个均值最高。

**PBShareRouter — Opportunity-Aware Routing Under a Shared Premium Budget**
- [2612.18560](https://arxiv.org/abs/2612.18560) · 2026-12-11 · cs.AI `[本轮核实]`
- 方法：多用户共享 premium 预算下的在线路由，**primal-dual** 控制 premium 分配；全局预算对偶 + 用户机会对偶。

**TokenSpend — Performance–Cost Management for Multi-Model LLM Routing**
- [2612.09187](https://arxiv.org/abs/2612.09187) · 2026-12-05 · cs.AI/LG `[本轮核实]`
- 方法：预测"这次会跑通吗 + 期望输出长度"（任务类别 + 输入长度先验），选最大化效用（成功率 vs token 成本）的模型；线性 + 神经网络两个 router。
- 结果：SWE-bench Verified 484 题 × 34 模型，NN router oracle 选对率 18.8%、平均 regret 16.6%。

### T2.4 系统侧 / 画像

**SHADOWPREFILL — Keeping Your Next Model Warm for Per-Step Model Routing**
- [2611.13176](https://arxiv.org/abs/2611.13176) · 2026-11-09 · cs.DC（含 Microsoft）`[本轮核实]`
- 方法：用空闲算力给"路由没选的模型"预 prefill 会话上下文，让下次切换命中 prefix cache；harvest 在途请求 SLO 余量。
- 结果：LLMRouter 路由 24 模型对，切换延迟降 8.5–21.4%、**token 成本降 22.5–46.1%**。

**SkillEval — Interpretable Ability Profiles via Cognitive Diagnosis**
- [2610.28767](https://arxiv.org/abs/2610.28767) · 2026-10-20 · 代码 [berkearda/skilleval](https://github.com/berkearda/skilleval) `[本轮核实]`
- 方法：认知诊断模型估 3811 模型的多维技能画像用于路由。
- 结果：省 >60% 成本同时性能提升——"cap_embed 升 per-skill"现成做法。

**COMPASS — Capability-Oriented Model Profiling（agentic router）**
- [2610.27822](https://arxiv.org/abs/2610.27822) · 2026-10-20 · cs.AI `[本轮核实]`
- 方法：LLM 走 routing recipe + 工具查证据 + 可选检查候选答案，**无需路由训练**。
- 结果：LLMRouterBench 69.85%（vs RLCascadeRouter 69.14%@$180）、DeepSWE 78.1%@$215。

**When Strong Reasoners Join the Pool**（companion to 2607.03436）
- [2611.04098](https://arxiv.org/abs/2611.04098) · 2026-11-03 · cs.LG `[本轮核实]`
- 结果：45,000 条 MATH-500，推理模型入池后 **union premium 仅 0.215–0.588pp**；oracle gap 应按池/协议/采样数报告。

**MARC — When the Cheapest Feasible Router Fails: Auditing Deployment Commitments**
- [2611.20417](https://arxiv.org/abs/2611.20417) · 2026-11-16 · cs.LG/CL `[本轮核实]`
- 结果：最便宜可部署路由 91.82% 会部署，但 32.22% 违约；MARC-P 把违约率降到 0.73%。

---

## 其余本轮抓到的近半年条目（简要，按相关性降序）

| 编号 | 标题 | 相关度 | 备注 |
|---|---|---|---|
| 2611.34161 | CoordRoute: Coordinated Multi-Model Routing for Maximum Compute-Budget Utility | ★★ | 算力预算下多模型协调 |
| 2611.33402 | Partial Routing: Trace-Tuned Delegation for Agentic Workflows | ★★ | 轨迹调优的部分委派 |
| 2611.30162 | AdaptRouter: Adaptive Routing across Evolving Tasks and Models | ★★ | 任务/模型动态变化自适应 |
| 2611.25754 | ADAPT: Abstention with Pool-Size-Aware Thresholds | ★★ | 显式 fallback + K-aware 阈值 |
| 2612.16328 | HarnessWeaver: Continual Self-Improvement via Model Routing + Harness Composition | ★★ | 双时间尺度自改进 |
| 2611.13209 | ARoute: Task-Aligned Batch and Streaming Model Routing | ★★ | 预算下 batch/stream 两变体 |
| 2610.26511 | RouterWorld: Latency-Aware LLM Routing Benchmark (AWS) | ★★ | 延迟一等 + 部分可观测基准 |
| 2609.18779 | CERA-MoA: Co-Evolving Routing with Continually Learning Agents | ★★ | router 与 agent 共演化（团队清单已收） |
| 2612.08681 | Specialists Hold, Generalists Discount: LLM Routing Auctions (NeurIPS 2026) | ★ | 供给侧定价博弈 |
| 2610.35230 | CarbonRouter: Carbon-Aware LLM Routing across Geo-DC | ★ | 碳感知多目标 |
| 2611.17554 | Online Allocation with Differential Privacy (NeurIPS 2026) | ★ | 边缘路由隐私 |
| 2611.08089 | SAE Interprets MoE (ByteDance) | ★ | MoE 专家可解释特化 |
| 2611.28099 | VidRouteBench: Budgeted Video-Generation Routing | ★ | "臂=模型×采样配置"可借鉴 |

---

## 关键归纳（对本项目）

1. **"练分类器路由"范式已到天花板，三条新主线替代之**：RL 直优、成本-质量方法论、系统/细粒度路由。
2. **画帕累托前必须先定"哪类成本"（MCR/ICR/ACR）和"路由是否可行"（routeability）**，否则前沿图可能自欺。
3. **现成的"帕累托"数值度量**：AIQ（CodeRouteBench）、cost-performance hypervolume（PISA）、CARS（CoSTA）。
4. **直接对口 xrouter-bandit 的近半年 bandit 工作**：Ballad（DAG 信用传播）、ADP-HT（预算 + K-bit 尾成本）、PBShareRouter（共享预算 primal-dual）。
5. **多轮/agentic 路由近半年最强证据**：CoSTA（历史上下文）、Relay-Router（prefix-cache 计费）、RIVET（response-informed，团队已吸收）。
6. **延迟维度存在 latency-aware 文献**：RouterWorld 2610.26511（★★「延迟一等」）、PACE 2609.10372 等；本调研前期因检索关键词缺漏而欠采样，**需专项检索 + device-router-bench 补测**后再下结论。