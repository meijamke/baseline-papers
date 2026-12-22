# WORKPLAN — 两仓模型路由算法开发范围去重 + 优先级 + 工单拆解

> 用户指令（lead 转达，2026-12-22）：先搞清楚 `baseline-papers` 和 `baseline-repos` 有哪些模型路由算法要开发（**不要重复做**），论文按综合得分排序优先级，然后做**工单拆解**；**本轮不写实现代码**。
>
> 依据（以两仓现有文档为准）：
> - `baseline-papers/审视与选型修订.md` §3.4（12 篇端边云模型/服务路由影响力全排序 1..12）；
> - `baseline-papers/SELECTION.md` / `SELECTION_RATIONALE.md`（选型与 P0/P1 修订）；
> - `baseline-repos/INTEGRATION.md`（论文 ↔ 官方/低星代码仓库对照）与 `baseline-repos/REPOS.md`（分门别类主清单）。
>
> 本文是**计划**，不是实现；单独成文，不修改 `INDEX.md` / `成本延迟口径辨析.md` / `README.md` 等共享汇总（由 lead 统一更新）。

---

## 一、去重后的唯一名单：12 个模型路由算法（每个只归一边做）

> 去重结果：合并 `baseline-papers` 的 12 篇端边云模型/服务路由（§3.4）与 `baseline-repos` 的论文支撑官方/低星代码仓库（`INTEGRATION.md` §二）后，**去重后仍是 12 个唯一算法**——repos 侧登记的 4 个官方码仓库（BABR / Pro-Router / Delegent / Structure-Aware-Uncertainty）本就是这 12 篇里的 4 篇，不新增算法。
>
> 分工原则（避免同一算法两边各做一遍；owner 唯一）：
> - **papers 侧（本仓 baseline-papers）= 开发实现**：① 论文复现（本地参考实现）——「无可用官方代码」的算法（Hybrid-LLM / ConsRoute / Hera / PACE / Self-REF）+ 官方码依赖过重的 BABR（纯 numpy 重写核心，见下）；② 接入官方实现——「有官方/复现代码」的 Pro-Router / Delegent / Structure-Aware-Uncertainty（工单 #66/#67/#68 建在本仓，不论文复现）。
> - **repos 侧（baseline-repos）= 只登记、不做实现**：仅在 `INTEGRATION.md` §二登记「有官方/复现代码」的仓库事实与链接（BABR 官方 / Pro-Router / Delegent / Structure-Aware-Uncertainty），**不论文复现、不接入实现、不恢复已删除的 implementations**。
> - **两边都不做**：3 篇——RSI-Router（显式移出待办）、HybridInfer（仓库 404）、Feasibility-Condition（position paper），原因显式见 §二/§四。

| # | 算法 | arXiv | 综合分(§3.4) | 唯一归属 | 分工 | 当前状态 |
|---|---|---|---|---|---|---|
| 1 | Hybrid-LLM | 2404.14618 | 94 | **papers** | 论文复现（本地参考实现） | ✅ 已实现（20 passed） |
| 2 | Self-REF | 2410.13284 | 67 | **papers** | 论文复现（confident-token 路由 + 拒答，可注入置信信号接口 + 合成降级） | ⏳ 未实现（P1 待办） |
| 3 | Hera | 2605.24598 | 54 | **papers** | 论文复现（本地参考实现） | ✅ 已实现（40 passed） |
| 4 | BABR | 2612.02027 | 50 | **papers + repos 双轨**（见下说明） | papers：官方码依赖重 → 本地 numpy 复现核心；repos：官方 `XLIAaron/BABR` 仅登记 | ✅ 已实现（42 passed）+ 官方码登记 |
| 5 | Pro-Router | 2608.28726 | 47 | **papers**（接入官方实现） | 接入官方实现（不论文复现） | ⚠️ 仅官方码（P1 待办） |
| 6 | ConsRoute | 2603.21237 | 39 | **papers** | 论文复现（本地参考实现） | ✅ 已实现（18 passed） |
| 7 | PACE | 2609.10372 | 31 | **papers** | 论文复现（本地参考实现） | ✅ 已实现（33 passed） |
| 8 | RSI-Router | 2609.34712 | 28 | **两边都不做** | 无公开代码/权重；subtask 级窄、延迟未定义 | ⛔ 未实现（显式移出待办，原因见 §二） |
| 9 | Delegent | 2611.33098 | 26 | **papers**（接入官方实现） | 接入官方实现（不论文复现） | ⚠️ 仅官方码（P1 待办） |
| 10 | Structure-Aware-Uncertainty | 2612.22031 | 26 | **papers**（接入复现包） | 接入复现包（不论文复现） | ⚠️ 仅复现包（P1 待办） |
| 11 | HybridInfer | 2609.30270 | 20 | **两边都不做** | GitHub 仓库 404 | ❌ 不可实现 |
| 12 | Feasibility-Condition | 2611.05394 | 12 | **两边都不做** | position paper（无数值/无实现） | ❌ 不可实现 |

**BABR 双轨说明（唯一的「两边都出现」，但不重复）**：官方 `XLIAaron/BABR` 依赖 `pandas/scipy/sklearn/pyarrow` 且需 `canonical_{mmlu,hotpotqa}.parquet`（未随仓库发布）+ GPU/API 预处理，无法直接离线跑；故 papers 侧把其路由算法核心用纯 numpy 重写为可测试的本地参考实现（`implementations/babr`，fidelity 边界见该目录 README），repos 侧仅把官方仓库登记为「论文支撑代码仓库」作事实与链接，**不重写**。两边口径不同，各司其职。

---

## 二、优先级：按 §3.4 综合得分 1..12 作做事顺序 + 阶段性计划

> 上述 12 篇的 §3.4 综合分即做事顺序（1..12），分三阶段；各算法当前状态一并标注。

| 阶段 | 待办顺序（严格按 §3.4 综合分） | 动作 | 当前状态 | 说明 |
|---|---|---|---|---|
| **P0 · 已实现（5）** | Hybrid-LLM(94)、Hera(54)、BABR(50)、ConsRoute(39)、PACE(31) | 论文复现（本地参考实现） | ✅ 本地参考实现，pytest 全绿 | issue #44/#46/#50/#49/#48 已闭合；本轮无需新工单 |
| **P1 · 待办（4，严格按分）** | **Self-REF(67)** → **Pro-Router(47)** → **Delegent(26)** → **Structure-Aware-Uncertainty(26)** | Self-REF=论文复现；其余 3=接入官方/复现实现（owner 本仓） | ⏳ Self-REF 未实现；⚠️ 其余 3 仅官方/复现代码（未实测运行） | Self-REF 前置：需置信 token/logprobs → 可注入 `ConfidenceProvider` 接口 + 合成降级（同已有实现约定），故虽第 2 分仍可做、列第一顺位；3 个接入工单 owner=baseline-papers，#66/#67/#68，repos 仅登记 |
| **P2 · 不做（3，显式移出待办）+ 不可实现** | RSI-Router(28)、HybridInfer(20)、Feasibility-Condition(12) | 不做 | ⛔/❌ | **RSI-Router(28) 分数高于 Delegent(26)/Structure-Aware(26)，但显式移出待办**（非默默跳过）：§3.4.3 原文「延迟未定义、无代码、subtask 级窄」+ §4「短名单仍不选 RSI」——无公开代码/权重、可实现性最低；HybridInfer=仓库 404 不可实现；Feasibility-Condition=position paper 无数值/无实现 |

> 说明：P0 的 5 个已实现基线中，Hybrid-LLM / Hera / BABR 三者的「质量-成本」论文口径延迟缺失，按 AGENTS 红线 4，将来在 DeviceRouterBench 需补测延迟轴；此属 DeviceRouterBench 的评测工作，不在本两仓开发范围内，此处仅作交接标注。

---

## 三、工单拆解（12 条，每条含目标/要做什么/接口契约/验收/依赖/工作量/优先级）

> 输入输出契约沿用 `SELECTION.md` §五 的实现约定：输入「观测 + 候选 endpoint 列表」→ 输出「选中的 endpoint（或排序）」；纯 Python 可测试包，不依赖网络/真机/付费 API；训练离线可复现；自带 pytest；可注入接口 + 合成数据降级并如实写 fidelity 边界。
> 「接入官方实现」的契约：不以本地重写为目的，只验证官方代码可安装运行 + 写接入说明（依赖、输入输出、demo、成本/延迟口径与 DeviceRouterBench 映射）。

| # | 目标算法 | 要做什么 | 输入输出 / 接口契约 | 验收标准 | 依赖（前置） | 预估工作量 | 优先级 | issue |
|---|---|---|---|---|---|---|---|---|
| 1 | Hybrid-LLM | 已实现，无新工作（如需升 fidelity：替换 `FeatureExtractor`/`QualityScorer` 为真实 DeBERTa/BART score，代码无需改动） | 观测(query)+候选 endpoint→选中 endpoint | pytest 20 passed | 无 | — | P0 | #44（闭合） |
| 2 | Self-REF | 论文复现（confident-token 路由 + 拒答） | 可注入 `ConfidenceProvider` 接口（置信 token/logprobs）+ 候选 endpoint → 选中/拒答；合成降级（同已有实现约定） | 可注入置信信号下训练离线可复现 + pytest + README 写 fidelity 边界 | 论文无公开代码 → 论文复现；真实置信信号当前无，用接口 + 合成降级规避 | 高 | P1（待办第 1 顺位，#70） | [#70](https://github.com/meijamke/baseline-papers/issues/70) |
| 3 | Hera | 已实现，无新工作 | step 级观测+候选 endpoint→选中 endpoint | pytest 40 passed | 无 | — | P0 | #46（闭合） |
| 4 | BABR | 已实现（本地 numpy 复现）；官方码仅供核对，不接入 | 观测+候选 endpoint→commit/continue/defer-human | pytest 42 passed | 无 | — | P0 | #50（闭合） |
| 5 | Pro-Router | 接入官方 `xinyuangui2/pro-router` 作多模态边缘-云基线（先验证） | 多模态 prompt + logprobs 四特征→sigmoid 置信→endpoint | 官方 demo 可跑 + 接入说明 + 标注「verifier 只训于 Qwen2.5-VL-7B 不可迁移、成本轴缺位」两风险 | 官方代码（Apache-2.0，pip 仅 NumPy） | 中 | P1（待办第 2 顺位） | [#66](https://github.com/meijamke/baseline-papers/issues/66) |
| 6 | ConsRoute | 已实现，无新工作 | 观测（需 DLM 隐状态）+候选 endpoint→选中 endpoint | pytest 18 passed | 无 | — | P0 | #49（闭合） |
| 7 | PACE | 已实现，无新工作 | 观测+候选 endpoint（cache/检索/LLM 三级）→选中 endpoint | pytest 33 passed | 无 | — | P0 | #48（闭合） |
| 8 | RSI-Router | 无公开代码/权重，显式移出待办（§3.4.3「延迟未定义、无代码、subtask 级窄」+ §4「短名单仍不选 RSI」） | — | — | 需社区复现/权重（当前无） | — | P2（不做） | — |
| 9 | Delegent | 接入官方 `castorini/delegent` 作端-云多智能体 harness 基线（先验证） | 本地 SLM + 云端 frontier 委派→端/云指派 | 官方代码可跑 + 接入说明 + 标注「非经典成本-延迟路由器、延迟独立报告」 | 官方代码（Apache-2.0，14★） | 中 | P1（待办第 3 顺位） | [#67](https://github.com/meijamke/baseline-papers/issues/67) |
| 10 | Structure-Aware-Uncertainty | 接入复现包（4open.science）作端-云 coding-agent 路由基线（先验证） | 不确定度量→端/云指派 | 复现包可跑 + 接入说明 + 标注「延迟缺失、场景窄」 | 匿名复现包（非 GitHub） | 中 | P1（待办第 4 顺位） | [#68](https://github.com/meijamke/baseline-papers/issues/68) |
| 11 | HybridInfer | 仓库 404，不可实现 | — | — | 官方仓库恢复/更名 | — | P2（不可实现） | — |
| 12 | Feasibility-Condition | position paper 无数值/无实现，不可实现 | — | — | — | — | P2（不可实现） | — |

> 本轮「要写实现代码」的新工单为 0：5 个 P0 已实现（issue 闭合）；4 个 P1 待办（Self-REF 论文复现 #70 + 3 个接入官方实现 #66/#67/#68）为**未来按需触发**（本轮不写代码）；3 个 P2 为不做/不可实现（原因显式见 §二）。鉴于 AGENTS.md「串行派工、一次一个工单」，P1 四个待办按严格综合分 Self-REF(67) → Pro-Router(47) → Delegent(26) → Structure-Aware-Uncertainty(26) 串行触发，每个经 lead 验收合并后再派下一个。

---

## 四、「不要重复做」清单（对照两仓现有内容）

| 类别 | 项目 | 结论 | 原因 |
|---|---|---|---|
| repos 已删的实现（6） | `routellm`、`llmrouter`、`semantic-router`、`switchyard`、`vllm-semantic-router`、`weave-router` | **不再恢复** | 2026-12-22 用户决定删除 `baseline-repos/implementations/`；只作高星调研登记（`REPOS.md` §A/§B） |
| papers 已删的 P1 实现（3） | `routerdc`、`adp-ht`、`routeweaver` | **不再恢复** | 纯云端「仅算法范式借用」，非端边云基线；2026-12-22 用户决定删除 |
| RouteLLM（2406.18665） | papers #42（关） / repos #6（删） | **两边都不再实现** | 已去重：用官方 `lm-sys/RouteLLM`（5.8k★ 高星库）作外层基线，本仓不复现；repos `implementations/routellm` 已删 |
| 已实现的 5 个端边云基线 | Hybrid-LLM / ConsRoute / Hera / PACE / BABR | **不重做、不换人、不补选** | §4 定案全部保留；候选池内无「影响力 + 可实现性」同时更优的替代者 |
| 有官方/复现代码的 3 个 | Pro-Router / Delegent / Structure-Aware-Uncertainty | **papers 不论文复现** | 避免与官方/复现代码重复；「接入官方实现」由 **papers 本仓**承担（P1，工单 #66/#67/#68），repos 侧仅在 `INTEGRATION.md` 登记、不做实现 |
| BABR 双轨 | papers 本地 numpy 复现 + repos 官方码登记 | **不算重复，各司其职** | 官方码依赖重无法离线跑（详见 §一说明）；本地复现供 DeviceRouterBench，官方码仅登记核对 |
| 无代码/不可实现的 3 个 | RSI-Router / HybridInfer / Feasibility-Condition | **本轮不做** | RSI-Router 无公开代码/权重且 subtask 级窄（§3.4.3/§4 显式移出待办）；HybridInfer 404；Feasibility-Condition position paper；若未来新开源复现再行补录（见 `INTEGRATION.md` §五） |

---

## 五、本期输出与后续

- 本文 `WORKPLAN.md` 为计划文档；本轮**不写实现代码**。
- 新建 P1 待办工单 4 张：Self-REF 论文复现 [#70](https://github.com/meijamke/baseline-papers/issues/70)、Pro-Router 接入官方实现 [#66](https://github.com/meijamke/baseline-papers/issues/66)、Delegent 接入官方实现 [#67](https://github.com/meijamke/baseline-papers/issues/67)、Structure-Aware-Uncertainty 接入复现包 [#68](https://github.com/meijamke/baseline-papers/issues/68)；已实现的 5 个沿用原 issue（#44/#46/#49/#48/#50）。
- 交接：P0 五基线将来进入 DeviceRouterBench 帕累托评测时，需补测延迟/成本换算（红线 4），口径参考 `baseline-papers/BENCHMARKS.md` 与 `baseline-repos/BENCHMARKS.md`；此超出本两仓开发范围。