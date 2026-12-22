# architectures/ — 已实现 5 个算法的架构文档

> 本目录为 issue #71「先为已实现的 5 个写架构方案（根据论文），再审视 5 个实现是否符合」的产出。
> **本轮只写文档，不改实现代码**（架构审视发现的 gap 只列不改）。

## 文档分层（据 issue #71 最终定稿，三层互不混写）

每个算法（Hybrid-LLM / Hera / BABR / ConsRoute / PACE）在 `architectures/<slug>/` 下有三份文档：

| 文档 | 依据 | 内容 |
|---|---|---|
| `plan.md` | **据论文**（notes + 原文章节/式号） | A. 架构方案：路由算法与路由思想（决策单元/输入信号/打分预测/路由规则/训练信号/目标函数/质量·成本·延迟口径，引原文） |
| `views.md` | **据架构方案**（论文，不是据代码） | B. 架构视图（系统级结构抽象：上下文/分层/数据视角/关键决策/训练更新）+ 设计视图（模块职责与接口/依赖方向/数据结构/扩展点） |
| `code-4plus1.md` | **据代码**（`implementations/<slug>/` 实际文件，file:line 依据） | C. Kruchten 4+1 视图：逻辑/进程/开发/物理/场景（每个视图 = 视图说明 + Mermaid 图 + 代码依据） |

> 注意：**架构视图、设计视图 = 据架构方案（论文）**；**4+1 视图 = 据代码**。两套文档分开。
> 4+1 只有逻辑/进程/开发/物理/场景这五个视图；「数据视角」属于 `views.md` 的架构视图，不塞进 4+1。

## 审视产出

实现是否符合架构方案的逐项审视见仓库根目录 **[`IMPLEMENTATION_AUDIT.md`](../IMPLEMENTATION_AUDIT.md)**（结论 / gap list / 证据 file:line / 修复建议）。

## 清单

| 算法 | arXiv | 架构方案 | 架构视图+设计视图 | 4+1 视图（据代码） |
|---|---|---|---|---|
| Hybrid-LLM | 2404.14618 | [plan.md](hybrid-llm/plan.md) | [views.md](hybrid-llm/views.md) | [code-4plus1.md](hybrid-llm/code-4plus1.md) |
| Hera | 2605.24598 | [plan.md](hera/plan.md) | [views.md](hera/views.md) | [code-4plus1.md](hera/code-4plus1.md) |
| BABR | 2612.02027 | [plan.md](babr/plan.md) | [views.md](babr/views.md) | [code-4plus1.md](babr/code-4plus1.md) |
| ConsRoute | 2603.21237 | [plan.md](consroute/plan.md) | [views.md](consroute/views.md) | [code-4plus1.md](consroute/code-4plus1.md) |
| PACE | 2609.10372 | [plan.md](pace/plan.md) | [views.md](pace/views.md) | [code-4plus1.md](pace/code-4plus1.md) |
