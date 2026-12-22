# 选型理由（SELECTION_RATIONALE）—— 正面回答「云侧模型路由」质疑

> 触发：用户质疑「入选的实现里，一些模型路由算法属于云侧模型路由」。本文件逐条判明 P0 的 8 个算法的拓扑归属，说明云侧项为何仍入选、在 DeviceRouterBench 上如何评测，并给出修订后的选型。红线与原文依据见 `notes/` 与 `INDEX.md`。

> **2026-12-22 更新：用户决定删掉 P1 实现。** 本文件判明的 3 个纯云端「仅算法范式借用」项（RouterDC / ADP-HT / RouteWeaver）的实现已从 `implementations/` 删除（`routerdc`/`adp-ht`/`routeweaver`）。`implementations/` 现只保留 5 个端边云直接可比基线（ConsRoute / Hybrid-LLM / Hera / PACE / BABR）。端边云/端端代表的影响力审视与补选结论见 `审视与选型修订.md`。

## 一、结论先行（正面回答）

**质疑成立。** P0 的 8 个算法中，**5 个是端边云、3 个是纯云端多模型路由**：

- **端边云（直接可比基线，5 个）**：ConsRoute、Hybrid-LLM、Hera、PACE、BABR。
- **纯云端多模型路由（仅算法范式借用，3 个）**：RouterDC、ADP-HT、RouteWeaver。

这 3 个云侧项的论文拓扑没有端/边/设备层级，**不是端边云/端端基线**；原 `SELECTION.md` 把它们当「范式代表」列入 P0，是**把「范式代表」与「端边云基线」两个概念混同了**，用户的质疑正确。

**修订后的选型**：P0 收敛为 5 个端边云直接基线；RouterDC、ADP-HT、RouteWeaver 降级为 **P1，并显式标注「仅算法范式借用（非端边云基线）」**。详见第五节。

## 二、逐条拓扑归类（8 个 P0，每条引原文）

| 算法 | 拓扑归类 | 依据（notes 引论文原文/章节） |
|---|---|---|
| **RouterDC** (2409.19886) | **纯云端多模型路由** | 7 候选全为开源云端模型（Mistral-7B/…/Llama-3-8B，7B~8B）；「All experiments are run on NVIDIA A100 80GB GPUs.」（§4.1）；notes：「无端边云/端侧设备概念…路由是在服务器端选择模型」 |
| **Hybrid-LLM** (2404.14618) | **端边云（edge-cloud 两层）** | 图2 caption「Routing between edge and cloud.」；§1「route easy queries to small models hosted on their **edge devices** (laptops/smartphones) and only call the API for the more complex queries」 |
| **ADP-HT** (2611.05835) | **纯云端多模型路由** | notes：「云端/API 模型池（OpenRouter 等，GPT-5.6 Sol/Claude Opus 5/Kimi K3/GLM 5.2）预算约束在线路由 + 重试，**非端边云/端端**」 |
| **Hera** (2605.24598) | **端边云（device-cloud 两层）** | notes：「端-云（device-cloud），最接近端边云（单设备-单云二值拓扑，无独立 edge 层）」 |
| **RouteWeaver** (2610.19705) | **纯云端多模型路由** | notes：「可映射 step 级（Worker 池抽象为设备/云端点）」；「6 Worker 需本地 A100 或 OpenRouter API 配置」——论文 Worker 为 LLM 池，**无设备/边/云层级**，是抽象映射而非论文自有拓扑 |
| **PACE** (2609.10372) | **端边云（edge-cloud 三级级联）** | notes：「三级级联跨边云…matches the robot's **edge–cloud split**（§VI）；部署于机器人（edge 端）+ 云端 LLM/检索」 |
| **ConsRoute** (2603.21237) | **端边云（三层）** | notes：「端边云三层（DLM 设备 / ELM 边缘 / CLM 云端）」 |
| **BABR** (2612.02027) | **端边云（端-云-人级联）** | notes：「本地（A10 GPU 4-bit 量化）+ 云（GPT-5.4）+ 人工 deferral 的多阶段级联（最接近端-云-人拓扑，§2 引 "Reliable Edge–Cloud–Expert Cascades" 为近缘）」 |

> 说明：8 个 P0 中**没有原生「端端（质量-延迟）」算法**。这与 `INDEX.md` 核心结论 4 一致——「除此之外无专门端端设备路由论文」；端端口径由端边云 3D 纸（ConsRoute / PACE）去掉成本轴退化获得，`RouterWorld`（2610.26511）是唯一原生端端「质量×延迟」**基准**（benchmark，非可复用算法，故不在 P0）。

## 三、入选理由：端边云「直接可比」 vs 云侧「仅算法范式借用」

### 3.1 端边云 5 个 —— 对 edge-router 直接可比，对 AgentRouter 可退化端端

| 算法 | 对 edge-router（端边云） | 对 AgentRouter（端端） |
|---|---|---|
| ConsRoute | **直接可比**（质量-成本-延迟三维齐全，三层拓扑） | 可退化（去成本轴 → 质量-延迟；需隐状态，降级设计见下） |
| PACE | **直接可比**（延迟 PTFR 为主目标 + 成本约束，edge-cloud 三级） | 可退化（去成本轴 → 质量-延迟；原生 latency-aware） |
| Hybrid-LLM | **直接可比**（edge-cloud 查询难度阈值路由） | 可退化（补延迟轴后成质量-延迟） |
| Hera | **直接可比**（device-cloud step 级路由） | 可退化（step 级选端点，补延迟轴） |
| BABR | **直接可比**（本地+云+人工级联 + 证书） | 可退化（commit/continue/defer 端点选择，补延迟轴） |

### 3.2 云侧 3 个 —— 仅「算法范式借用」，不是端边云基线

这 3 个论文本身只在云端多模型池里路由（无端/边/设备拓扑）。它们仍入选的**唯一理由**是：其**路由策略是拓扑无关的**（输入=观测+候选端点列表 → 输出=选中端点），可以**重实现后套到 DeviceRouterBench 的端边云端点集上**，借用的是**算法范式/组件**，不是论文的评测拓扑。

| 算法 | 借用的范式/组件 | 对 edge-router / AgentRouter 的价值 |
|---|---|---|
| RouterDC | 学习式 router（双对比学习：样本-LLM 对比 + 样本-样本对比） | **仅算法范式借用**（embedding→余弦→softmax→argmax 单模型选择器拓扑无关）；端边云「学习式 router」已由 ConsRoute(MLP) / Hybrid-LLM(DeBERTa) 覆盖，RouterDC 增量是「双对比训练法」组件 |
| ADP-HT | 预算/在线 bandit（contextual bandit + K-bit 分位数尾成本 + shadow price 预算惩罚） | **仅算法范式借用**；bandit 范式在 125 篇中**无端边云代表**，故须借用云侧（对口 mapping.md 缺口① 预算形式化） |
| RouteWeaver | agent 多步「模式选择 + step 级 Worker 路由」（COMET-GRPO） | **仅算法范式借用**；端边云 agent 多步已由 Hera 覆盖，RouteWeaver 增量是「模式选择（single/multi/agentic）」组件 |

## 四、对照 AGENTS.md 红线 4（DeviceRouterBench 补延迟/成本）

红线 4：**「只做『质量-成本』无延迟的，两条前沿都不直接适配，需在 DeviceRouterBench 补测延迟」**。

- **云侧 3 个（RouterDC / ADP-HT / RouteWeaver）**：论文均为「质量-成本、延迟缺失/仅报告」——**承认它们不适合作端边云/端端基线**；在 DeviceRouterBench 上它们被**重实现为拓扑无关路由器**，套到 bench 的端边云端点集，其「质量」用 bench 成功/正确标签、「成本」用 bench token 计费、「延迟」用 bench 每步 seconds 补测——即**评测口径由 bench 补全，算法只是被借用的决策策略**。
- **端边云 5 个中质量-成本无延迟的（Hybrid-LLM / Hera / BABR）**：同样按红线 4 在 bench 补延迟（Hybrid-LLM 补每步 seconds、Hera 已有 Time(s) 报告列但需进 bench 口径、BABR 补 GPU-hours→seconds）。PACE（PTFR 主目标）与 ConsRoute（端到端 ms）已有延迟轴，直接对齐。
- **结论**：云侧 3 个与「质量-成本无延迟」的端边云 3 个，都不「直接适配」端端 2D；它们作为基线的前提是 **DeviceRouterBench 补延迟 + 成本换算**，这一点在原 SELECTION.md 中未显式声明，是选型陈述的疏漏，本文件予以纠正。

## 五、修订建议（修订后的选型）

1. **承认偏差**：原 SELECTION.md 以「范式覆盖」为主轴，把 3 个纯云端「范式代表」也列进 P0，未区分「端边云基线」与「算法范式借用」；用户质疑成立，予以纠正。

2. **修订后的 P0 / P1**：

| 优先级 | 算法 | 拓扑 | 定位 |
|---|---|---|---|
| **P0（端边云直接基线，5）** | ConsRoute、Hybrid-LLM、Hera、PACE、BABR | 端边云 | 直接可比 edge-router；去成本轴退化可比 AgentRouter |
| ~~P1（仅算法范式借用，3）~~ | ~~RouterDC、ADP-HT、RouteWeaver~~ | 纯云端 | **2026-12-22 用户决定删除**（拓扑无关重实现套到端边云端点集；非端边云基线，已从 `implementations/` 移除） |

3. **是否补选**：125 篇内**无原生「端端（质量-延迟）」设备路由算法**（INDEX 结论 4），端端由 ConsRoute / PACE 去成本轴覆盖；**bandit 范式无端边云代表**，ADP-HT 原以「范式借用」降 P1，但**2026-12-22 用户已决定删除**——如需 P0 端边云 bandit，需专项检索（超出本轮 125 篇范围，另行派单）。

4. **执行影响**：8 个算法（#43~#50）曾按原 P0 全部落盘为 `implementations/` 离线参考实现（各目录自带 pytest，已按 lead 通用要求以可注入接口 + 合成数据降级、README 写明 fidelity 边界）。**2026-12-22 用户决定删除 3 个纯云端实现**（RouterDC / ADP-HT / RouteWeaver），`implementations/` 现只保留 5 个端边云直接可比基线（ConsRoute / Hybrid-LLM / Hera / PACE / BABR），在 DeviceRouterBench 帕累托评测中作为「直接可比基线」报告。补选/换人的审视结论见 `审视与选型修订.md`。