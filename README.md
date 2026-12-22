# 模型路由算法 · 论文实现基线（调研库）

> 用 git 单独管理「最近半年模型路由算法最出名论文及实现」的调研结果。**分门别类，不散乱**：总览见本 README，分类主清单见 `INDEX.md`，逐篇精确精读见 `notes/`。

## 1. 检索关键词（完整记录）

### 1.1 独立 arXiv 兜底检索（9 组，脚本 `scripts/arxiv_search.py`）
| 组名 | arXiv search_query |
|---|---|
| model-routing | `all:"model routing"` |
| llm-router | `all:"LLM routing" OR all:"LLM router"` |
| cascade-llm | `all:cascade AND all:router AND (all:LLM OR all:"language model")` |
| edge-cloud | `(all:"edge-cloud" OR all:"device-cloud" OR all:"cloud-edge" OR all:"on-device") AND (all:inference OR all:LLM OR all:"language model")` |
| agent-routing | `all:"agentic routing" OR all:"agent routing" OR all:"multi-turn routing"` |
| collab-inference | `all:"collaborative inference" AND all:edge` |
| speculative-routing | `all:"speculative decoding" OR all:"speculative routing"` |
| token-level | `all:"token-level routing" OR all:"token routing"` |
| edge-inference | `all:"edge inference"` |

### 1.2 种子清单来源
`AgentRouter/docs/模型路由·2026最新论文清单.md`（仓库作者人工筛选，检索口径 `LLM + model routing / router + cascade / agent routing RL / agentic routing`，时间窗 2026-01-01 → 2026-11-10）。

### 1.3 GitHub 仓库检索
`llm router`、`model routing`、`llm cascade`、`llm routing model router cascade`（GitHub Search API，sort=stars）。

## 2. 方法（可复现）

1. **种子 + 独立兜底各一遍**：种子清单（人工精选）+ 6 组 arXiv 关键词独立检索，合并去重。
2. **逐条 arXiv 核实**：`export.arxiv.org/api/query?id_list=…` 批量核实标题/日期/摘要（种子 61/61 全部解析成功）。
3. **精读（非摘要）**：21 篇高相关论文派 7 个 agent 读 **arXiv HTML 全文**，提取精确的**质量/成本/延迟定义**（引原文）+ 算法 + 代码实现状态。详见 `notes/`。
4. **网络失败指数退避重试 5 次**（间隔 1/2/4/8/16s），仍失败才标注「获取失败/待核实」，不编数。

## 3. 核实状态约定

- **已核实**：21 篇精读（全文级）+ 61 篇种子批量核实（元数据级）。
- **代码「能跑」判定**：仅当 agent 实际访问到仓库/README 且确认可安装运行时才写「能跑」，否则写「无公开代码」。
- **定义缺失**：论文未定义某项（尤其延迟），一律写「论文未定义」，绝不猜。

## 4. 关键结论（一句话）

**「延迟」维度存在 latency-aware 文献（前期欠采样，勿当结论）**：级联/RL 与 agent 多步类论文（RLCascadeRouter、Hera、CoordRoute、GraphPlanner、RouteWeaver、RIVET、Handoff、CERA-MoA 等）中，不少确实**只优化「质量×成本」，延迟未定义或仅作报告/约束项**；端边云系统类（ConsRoute、HybridInfer）与 **ProgRouter** 把延迟纳入指标（质量-成本-延迟 或 质量-能耗-时间）。但延迟维度并非文献稀少——**存在 latency-aware 文献（RouterWorld 2610.26511、PACE 2609.10372 等）**，本调研前期因检索关键词缺漏而欠采样，**需专项检索 + device-router-bench 补测**后再下结论。详见 `INDEX.md` 逐篇 Q/C/L 三列。

## 5. 目录结构

```
README.md       总览 + 关键词 + 方法 + 关键结论
survey.md       广谱 TOP 榜（T0 奠基 / T1 2026 上半年 / T2 最新，含 OpenAlex 引用数）
mapping.md      与你三仓（agent-router / xrouter-bandit / DeviceRouterBench）的对照 + 吸收建议
INDEX.md        分类主清单（每篇质量/成本/延迟定义精确摘要 + 笔记链接）
notes/          21 篇全文精读笔记（每篇一个文件）
成本延迟口径辨析.md  逐篇成本实质 + 是否含延迟（复核后）
scripts/        arxiv_search.py / verify_seed_ids.py（可复现）
data/           原始检索结果 + 种子核实结果
raw/            原始论文全文 dump（成本-延迟口径逐字复核依据）
```

## 6. 已实现的基线（`implementations/`，2026-12-22：12 篇全部实现）

按 `WORKPLAN.md` 实现（由 dsh-superagent 实现、lead 验收合并；每个目录自带 pytest 与 README fidelity 边界）。
架构文档在 `architectures/<slug>/`：`plan.md`（架构方案·据论文）、`views.md`（架构视图+设计视图·据架构方案）、`code-4plus1.md`（4+1 视图·据代码）；实现审视见 `IMPLEMENTATION_AUDIT.md`。

| 目录 | 算法 | arXiv | 综合分 | pytest |
|---|---|---|---|---|
| `hybrid-llm` | Hybrid-LLM | 2404.14618 | 94 | 20 passed |
| `self-ref` | Self-REF | 2410.13284 | 67 | 21 passed |
| `hera` | Hera | 2605.24598 | 54 | 40 passed |
| `babr` | BABR | 2612.02027 | 50 | 42 passed |
| `pro-router` | Pro-Router | 2608.28726 | 47 | 24 passed |
| `consroute` | ConsRoute | 2603.21237 | 39 | 18 passed |
| `pace` | PACE | 2609.10372 | 31 | 33 passed |
| `rsi-router` | RSI-Router | 2609.34712 | 28 | 44 passed |
| `delegent` | Delegent | 2611.33098 | 26 | 25 passed |
| `structure-aware-uncertainty` | Structure-Aware-Uncertainty | 2612.22031 | 26 | 42 passed |
| `hybridinfer` | HybridInfer | 2609.30270 | 20 | 46 passed |
| `feasibility-condition` | Feasibility-Condition | 2611.05394 | 12 | 61 passed |

> 各实现为离线参考实现：按工单要求以可注入接口 + 合成数据降级；fidelity 边界见各目录 README。Pro-Router、Delegent 为接入官方实现；其余为论文复现（Structure-Aware-Uncertainty 的 4open.science 复现包未能接入 → 按论文本地参考实现）。
> 已删除的纯云端 P1 实现（RouterDC、ADP-HT、RouteWeaver）与旧 baseline-repos 实现不再恢复。
