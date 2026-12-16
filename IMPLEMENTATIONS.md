# 论文实现 / 代码链接与可复现状态

> 原则：作为「实现 + 评测」基线，优先选**有公开代码**的论文；无代码的标注「未见公开」，实现时以论文方法为准自实现。

## 1. 已确认有官方代码

| 论文 | 代码仓库 | 状态 |
|---|---|---|
| Pro-Router | https://github.com/xinyuangui2/pro-router | 仓库存在（shields 查询 0★，极新，属「最近半年」新仓库） |
| GraphPlanner | https://github.com/ulab-uiuc/GraphPlanner | 仓库存在（ICLR 2026 官方释放，星数待核实） |
| HybridInfer | https://github.com/SimranKoul2026/HybridInfer | 摘要声明释放「Android 测量 harness + 路由/评测管线」，shields 查询 `repo not found`（可能更名/转移，待核实） |

## 2. 摘要未附代码链接（实现时自实现）

- RLCascadeRouter（2608.15817）、Hera（2605.24598）、ConsRoute（2603.21237）
- Floe（2602.14302）、Unified AI Gateway（2609.06940）、CacheBridge（2609.00891）
- ProgRouter（2608.25992）、CERA-MoA（2609.18779）、RouteWeaver（2610.19705）、RIVET（2610.23239）、Handoff Curves（2610.15993）
- When Does Combining Language Models Help?（2606.27288）

## 3. 工业参考的实现线索

- **Apple 模型路由**：无完整开源；核心技术（LoRA 动态换载、Talaria 逐算子量化）可用现成框架（PEFT/LoRA、GPTQ/AWQ 混合位宽）复现其「三层路由」结构。
- **RouteFM**（2609.37362）：未见官方代码，方法为「跨环境情节化预训练 + 行为观测 → L=24 潜在能力 token」。
- **RSI-Router**（2609.34712）：未见官方代码，方法为「LLM 离散搜索进化（subtask mining + 策略/技能进化 + 帕累托择优）」。

## 4. 建议的首批实现基线（按投入产出排序）

1. **RLCascadeRouter**——MDP 级联 + 策略网络，端边云「质量-成本」主基线（无质量估计器，与 edge-router 的「零训练」形成对照）。
2. **Hera**——IL 冷启动 + cost-aware RL 的 step 级端/云路由，端边云「质量-成本(云调用)」主基线。
3. **Pro-Router**——有代码、token 级渐进 + 端云自适应 serving，端边云「质量-延迟-吞吐」基线。
4. **ConsRoute**——reranker 一致性 + 隐状态 + 贝叶斯阈值，端边云「质量-成本-延迟」基线。
5. **RouteLLM（lm-sys）**——早于 2026 但作为「学习式路由」经典对照保留（见 `baseline-repos/REPOS.md`）。
6. **When Does Combining Language Models Help?**——β 上限作为评测天花板与「路由收益是否显著」的判据。