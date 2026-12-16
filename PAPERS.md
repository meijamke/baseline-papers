# 已核实论文清单（分层）

> 说明：**Tier 1/2/3** 均已通过 arXiv API 逐条核实（标题/日期/摘要/会议）。「工业参考」来自 Apple 官方材料与 arXiv。「扩展清单」来自参考仓库 curated list，未逐一 arXiv 核实。标注 **★** = 与本项目（端边云/端端）直接相关、优先作为基线。

## Tier 1 · 端边云 / 端端直接相关（优先基线）

| 论文 | arXiv · 日期 · 会议 | 核心方法（一句话） | 帕累托维度 | 代码 |
|---|---|---|---|---|
| **Hera**: Learning Long-Horizon Coordination for Device-Cloud Collaborative LLM Agents ★ | [2605.24598](https://arxiv.org/abs/2605.24598) · 05-23 | step 级设备-云路由：IL 冷启动 + cost-aware RL 联合优化任务成功与云调用效率；ALFWorld/WebShop/AppWorld 上 92.5% 纯云成功率、仅 46.3% 步用云 | 质量-成本（云调用） | 未见官方公开（待核实） |
| **RLCascadeRouter**: Quality-Estimator-Free Cascade Routing via RL ★ | [2608.15817](https://arxiv.org/abs/2608.15817) · 08-16 | 把级联路由建模为 MDP（动作=停/选模型），轨迹回报直优性能-成本；10 个 RouterBench + 13 模型，未见模型无需重训 | 质量-成本 | 未见官方公开（待核实） |
| **ConsRoute**: Consistency-Aware Adaptive Query Routing for Cloud-Edge-Device LLMs ★ | [2603.21237](https://arxiv.org/abs/2603.21237) · 03-22 | 云-边-端三层：reranker 语义一致性软监督 + 复用 prefill 隐状态 + 聚类后贝叶斯优化阈值；近云性能(≥95%) 且端到端延迟/成本降近 40% | 质量-成本-延迟 | 未见公开 |
| **Pro-Router**: Token-Aware Progressive Model Routing with Adaptive Edge-Cloud Collaboration ★ | [2608.28726](https://arxiv.org/abs/2608.28726) · 08-28 | 两阶段渐进：prompt 预打分 + token 级验证器读采样分布决定发货或升级；自适应端云 serving 管道按每设备服务率排量 | 质量-延迟-吞吐 | [xinyuangui2/pro-router](https://github.com/xinyuangui2/pro-router) |
| **HybridInfer**: Thermal-Aware RL Tier Routing (On-Device/Edge/Cloud) ★ | [2609.30270](https://arxiv.org/abs/2609.30270) · 07-14 | 真机（骁龙 8 Elite）三层 Q-learning 路由，状态=热余量+复杂度，奖励权衡质量/延迟/成本/热；首个用设备热余量选推理层的真机工作 | 质量-延迟-成本-热 | [SimranKoul2026/HybridInfer](https://github.com/SimranKoul2026/HybridInfer)（可能更名，待核实） |
| **Floe**: Federated Specialization for Real-Time LLM-SLM Inference | [2602.14302](https://arxiv.org/abs/2602.14302) · 02-15 · IEEE TPDS | 联邦特化：边缘 SLM 持续特化 + 云端黑盒 LLM logit 级融合，实时低延迟 | 质量-延迟-隐私 | 未见公开 |
| **Unified AI Gateway**: Joint Model Routing and KV Cache Management ★ | [2609.06940](https://arxiv.org/abs/2609.06940) · 09-07 | 端侧网关统一「路由 + KV cache + 执行位置」联合管理，8 类负载 TTFT 1.25×–13.28× | 质量-延迟-成本 | 未见公开（综述+仿真） |
| **CacheBridge**: Efficient Cross-Model KV Transfer for Multi-Model LLM Serving | [2609.00891](https://arxiv.org/abs/2609.00891) · 09-01 | 首个跨模型 KV 传输系统，切换模型用 KV 迁移替代 re-prefill；Qwen3 14B→32B agent 服务 TTFT 降 30–98% | 延迟（切换成本） | 未见公开 |

## Tier 2 · Agent 多步路由（可映射到 step 级端边云/端端）

| 论文 | arXiv · 日期 · 会议 | 核心方法（一句话） | 代码 |
|---|---|---|---|
| **GraphPlanner**: Graph Memory-Augmented Agentic Routing | [2604.23626](https://arxiv.org/abs/2604.23626) · 04-26 · ICLR 2026 | workflow 生成=MDP，每步选 backbone+角色，异构图 GARNet 记忆 + 整管线 RL；精度 +9.3%、GPU 成本 186→1.04 GiB | [ulab-uiuc/GraphPlanner](https://github.com/ulab-uiuc/GraphPlanner) |
| **ProgRouter**: Online Progress-Guided Orchestration | [2608.25992](https://arxiv.org/abs/2608.25992) · 08-26 · EMNLP 2026 Findings | multi-view 任务进度打分 + progress gain 预测 + meta-gating，逐步路由平衡进度/时间/成本 | 未见公开 |
| **CERA-MoA**: Co-Evolving Routing with Continually Learning Agents | [2609.18779](https://arxiv.org/abs/2609.18779) · 09-16 | router 与 agent 策略共演化（iterative RL），mid-layer hidden states 估熟悉度、免全 rollout | 未见公开 |
| **RouteWeaver**: Weaving Mode Selection and Execution into Unified Routing | [2610.19705](https://arxiv.org/abs/2610.19705) · 10-14 | single/multi/agentic 三种模式统一进一个策略，COMET-GRPO 拆模式级/执行级优势 | 未见公开 |
| **RIVET**: Response-Informed Value Estimation for Multi-Turn Routing | [2610.23239](https://arxiv.org/abs/2610.23239) · 10-16 | 训练时条件化在已产生 response 上，减小中间步回报估计误差；MINT 上省 74.7% 调用成本 | 未见公开 |
| **Handoff Curves**: Initial Selection, Later Handoff, Supervision Targets | [2610.15993](https://arxiv.org/abs/2610.15993) · 10-11 | 34,204 次执行；换 supervision target（monotone fit / 剩余能力需求）比换架构更有效 | 未见公开 |

## Tier 3 · 上限 / 理论（评测天花板）

| 论文 | arXiv · 日期 | 核心方法（一句话） |
|---|---|---|
| **When Does Combining Language Models Help?**（共失败率 β 上限） | [2606.27288](https://arxiv.org/abs/2606.27288) · 06-25 | 输出单模型答案时准确率 ≤ 1−β（β=所有模型同题同时错）；67 模型实测数学 β=0.052、代码 β=0.079；训练前可测最大收益 |

## 工业参考（非论文，路由工程范本）

| 系统 | 出处 | 核心（一句话） |
|---|---|---|
| **Apple 模型路由**（Apple Intelligence） | [arXiv:2407.21075](https://arxiv.org/abs/2407.21075) + Apple ML Research | 三层路由：① 服务级（端侧 3B / Private Cloud Compute / ChatGPT）② 能力级（冻结基座 + rank-16 LoRA 动态换载）③ 精度级（Talaria 逐算子 2/4-bit，≈3.7 bit/weight）；端侧优先，TTFT≈0.6ms/token、30 tok/s |
| **RouteFM**: Pretrain Once, Route Anywhere | [2609.37362](https://arxiv.org/abs/2609.37362) | 路由做成基础模型：预训练一次、冻结，新场景靠几条行为观测自适应；λ 条件化免重训 |
| **RSI-Router**: Evolving Subtask-Level LLM Routing and Skills | [2609.34712](https://arxiv.org/abs/2609.34712) | 大模型当进化引擎，递归自改进「子任务级路由策略 + 模型专属技能」，无梯度纯离散搜索；平均省 51.7% 成本 |

## 扩展清单（来自参考仓库 curated list，未逐一 arXiv 核实）

> 出自 `AgentRouter/docs/模型路由·2026最新论文清单.md`，属「升级信号/评测/安全/系统」等细分簇，可作为基线补充，**使用前需再核实**：

- **Evaluating Escalation Signals**（2610.07354）——升级信号的「五种自欺」清单（difficulty-only 对照是硬要求）。
- **Dynamic LLM Routers are Often Misguided**（2610.02762）——6 个商业路由器无一胜过随机选两模型。
- **MixLLM**（2502.18482 · NAACL25）——contextual-bandit 动态路由 + 持续学习 + 候选集动态变化。
- **TwinRouterBench**（2605.18859）——agentic 路由评测（静态+动态）。
- **RouterWorld**（2610.26511）——371k 单轮 + 76k 多轮 agentic 轨迹，部分可观测。
- **SkillEval**（2610.28767）——认知诊断出可解释技能画像，用于路由省 60%。
- **COMPASS**（2610.27822）——LLM 走 recipe 的 agentic router（零训练）。
- 其余见参考仓库 `docs/模型路由·2026最新论文清单.md`（§A 级联、§E 安全、§F 服务侧、§G 分布式/联邦）。