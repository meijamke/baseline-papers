# 论文 ↔ 你们现有三仓 · 对照与吸收建议

> 对照对象（本地已读）：`agent-router`（AgentRouter，learning-to-rank + 实例选择层，NDCG 0.9493）、`xrouter-bandit`（LinUCB/Thompson 上下文 bandit，已有 pareto 图，结论"n-gram 是特征天花板"）、`DeviceRouterBench`（评测基准）。

## 一、三仓的"缺口"（对照近半年论文）

| 缺口 | 现有状态 | 最近半年论文给出的解 |
|---|---|---|
| ① bandit 无"预算/在线分配"形式化 | xrouter-bandit 只有 `质量 − λ·成本` 线性 reward | ADP-HT（2611.05835 预算+尾成本）、PBShareRouter（2612.18560 共享预算）、Ballad（2611.17241 信用传播） |
| ② 帕累托/成本-质量**评测指标未统一** | xrouter-bandit 有 `pareto_frontier.png`，但缺标准数值度量 | AIQ（CodeRouteBench）、hypervolume（PISA）、CARS（CoSTA）、Three Types 分类法 |
| ③ 特征天花板（n-gram 上不去） | 团队结论：要语义 embedding (M3) | MoER（2612.18311 用 MoE 路由模式替代 embedding）、SkillEval（2610.28767 多维技能画像） |
| ④ 切模型/KV 代价 | AgentRouter 靠"同设备优先"保守规避 | CacheBridge、SHADOWPREFILL（2611.13176）、Relay-Router（2612.10269） |
| ⑤ 多轮中间步无奖励 | AgentRouter 靠每步 GT 绕开（M1），M2 待做 | RIVET（团队已吸收）、CoSTA（2612.15189）、BABR（2612.02027） |
| ⑥ 升级/置信信号易自欺 | 团队已删 P(fail) | Routeability（2611.34825）、MARC（2611.20417）、Evaluating Escalation（团队清单） |

## 二、吸收优先级（建议）

**P0（先做，收益最直接）**
1. **评测指标统一**：引入 `AIQ`（CodeRouteBench 前沿下归一化面积）或 `cost-performance hypervolume`（PISA）作为帕累托单一数值度量；在 `xrouter-bandit/plot_pareto.py` 旁加 `eval/pareto_metrics.py`。
2. **先跑 routeability 诊断**：按 Routeability（2611.34825）思路，在 DeviceRouterBench / LLMRouterBench 上先验证"不同题不同模型最优"的分布，避免前沿图自欺。

**P1（实现方向，各对应一个仓）**
3. **xrouter-bandit**：把线性 reward 升级为"预算约束 + 尾部成本"（ADP-HT）或"信用传播"（Ballad），与现有 `self_credit.py` 对比。
4. **AgentRouter**：把 CoSTA 的"历史上下文进 router 输入"、Relay-Router 的"prefix-cache 计费 + 两段接力"作为 M2/M3 候选。
5. **特征侧**：MoER 的 MoE 路由模式作为 n-gram 天花板之外的候选信号（需在你们后端模型上验证可行性）。

**P2（视野）**
6. RL 直优（RLCascadeRouter/BABR）作为 M2"无每步 GT"时的长期替代；Three Types 分类法写进评测文档，明确你们在做 ICR 还是 ACR。

## 三、下一步：实现 → 评测 → 帕累托前沿（具体计划）

1. **实现**（择 2 项落地，建议 ①+③）：
   - 在 `xrouter-bandit` 实现 ADP-HT 的"预算约束 bandit"（K-bit 尾成本估计 + 剩余预算惩罚），作 `bandit_lin.py` 的兄弟模块 `bandit_budget.py`；
   - 在 `agent-router` 实现 CoSTA 式"对话历史上下文进 score 网络输入"（M2 无 GT 时的候选）。
2. **评测**：统一用 DeviceRouterBench / LLMRouterBench + CodeRouteBench 的 AIQ 口径；跑 routeability 诊断；每个路由器输出"成本-质量前沿 + AIQ/hypervolume + CARS"三个数值。
3. **帕累托前沿**：同一张图叠加——你们现有版本（八版 bandit、AgentRouter 三档）vs 新实现 vs 论文基线（RouteLLM、PISA、ADP-HT、Random、Always-Strong、Oracle）。横轴成本（¥ 或 token），纵轴正确率/pass rate，标注 AIQ 与 hypervolume。

> 待办依赖：Semantic Scholar 本轮 429 未取到 citationCount（已用 OpenAlex 替代）；RouteLLM 的 ICLR 2025 会议标注、FrugalGPT/MoA 官方仓库页子代理抓取超时（RouteLLM/MoA 的 GitHub 已由 lead 直连核实）。如需"按被引数"精确重排，改天重试 OpenAlex 批量即可。