# Delegent 架构视图 + 设计视图（据架构方案 · arXiv 2611.33098）

> 本文档为 **B. 架构视图 + 设计视图**，依据 `plan.md`（论文），**不是据实现代码**。4+1 视图（据代码）见 `code-4plus1.md`。

## 第一部分 · 架构视图（系统级结构与抽象）

### 视图说明

描述 Delegent 作为「端-云多智能体 harness」的系统结构：frontier 主导的主循环 + 本地 SLM 子代理 + 按角色 relay + 证据校验 + 短指令引导。受众 = 架构师 / 集成方。

### 系统上下文 / 角色与边界

```mermaid
flowchart LR
    U[用户] --> ML[主循环 frontend<br/>Claude Code]
    ML -->|主循环调用| F[云端 frontier<br/>GPT-6.1-Sol / Claude Opus 5.5]
    ML -->|委派 subtask| SLM[本地 SLM 子代理<br/>Qwen3.8-27B-FP8 / MiniCPM5-2B]
    SLM -->|短报告 + 证据| ML
    ML -->|最终答案| U
    RLY[relay: 按角色路由<br/>说 Anthropic Messages API] -.控制.-> F
    RLY -.控制.-> SLM
```

| 角色 | 位置 | 职责 |
|---|---|---|
| 云端 frontier 模型 | 云（OpenAI / Anthropic API） | 主导每个任务：计划、决定委派、写最终 patch/答案 |
| 本地 SLM 子代理 | 端（本地单 GPU，vLLM 自托管） | 每个子任务在各自工具循环 + 新上下文里做 legwork |
| relay | harness 层 | 按模型名路由调用（主循环→frontier，子代理/辅助→SLM） |
| 证据校验（search） | harness 层 | 报告每行证据在原文做 verbatim lookup |
| 短指令（Appendix A） | harness 层 | 引导 frontier 委派 tool-heavy 工作、收敛自用工具 |

### 系统级分层与关键抽象

- **端层** = 本地 SLM（vLLM）；**云层** = frontier API。§6 近缘 Minions 的「on-device and cloud」协作，Delegent 聚焦 long-horizon agentic 任务。
- **关键抽象**：把「谁做」化为**角色路由 + 委派**——主循环与子代理天然分属两档模型，**委派的是子任务而非整任务**；frontier 的上下文只收子代理的**最终报告**（不含工具输出），是其成本下降的核心机制（§2）。

### 数据视角（数据是什么、从哪来、到哪去）

| 数据 | 来源 | 去向 | 时点 |
|---|---|---|---|
| 任务/问题 | 用户 | 主循环（frontier） | 在线 |
| brief（委派指令） | frontier | SLM 子代理 | 在线 |
| 子代理工具输出（code search/测试/脚本/BM25/文档） | SLM 子代理 | 仅子代理自身上下文 | 在线 |
| 最终报告 + 证据 + 置信度 | SLM 子代理 | frontier 上下文（唯一回流） | 在线 |
| 证据 verbatim lookup | harness（search） | 报告标注 | 在线 |
| usage ledger（token/角色/秒） | relay | 成本/延迟核算 | 在线 |
| frontier 最终 patch/答案 | frontier | 用户 | 在线 |

### 关键设计决策与原因（引论文）

1. **frontier 永不交出最终答案**（§1）：*"the frontier model always produces the final answer, and the SLM only does the legwork"*——SLM 不必能独立解题，只需会做 legwork。
2. **只回流最终报告**（§2）：*"The frontier model's context receives only the final report of a subagent and none of its tool outputs"*——frontier 重读上下文成本随步数增长，砍掉工具输出直接降成本。
3. **委派子任务而非整任务**（§1）：区别于 cascades/routers，2B SLM 也能无损参与（Table 1/3）。
4. **无训练、可替换**（§1）：*"No router or model is trained, so either model can be swapped freely"*。
5. **成本是 frontier 计费口径**（§1）：*"By cost, we mean what the frontier model is charged, with prompt caching taken into account"*——SLM 本机所有、单独折算。

### 训练 / 更新视图

- **无训练**。两模型 drop-in 替换；harness 逻辑（relay/委派工具/证据校验）固定不变。
- 「引导」靠一段短指令（Appendix A），不是权重更新；效果依赖 frontier 遵循指令的程度（§5/§7）。

## 第二部分 · 设计视图（模块/组件级设计）

### 模块职责与接口

| 模块 | 职责 | 关键接口 |
|---|---|---|
| relay | 按模型名路由调用（主循环→frontier，子代理/辅助→SLM）+ prompt-cache key 管理 | `role(model) → frontier|slm` |
| 主循环（Claude Code） | agent loop + 子代理；frontier 主导 | `Agent` 工具（coding）/ `Delegate` 工具（search） |
| SLM 子代理 | 各自工具循环 + 新上下文跑 legwork | coding：Claude Code 默认工具；search：AREX-Turbo 4 工具 |
| 证据校验 | 报告每行证据 verbatim lookup | `evidence_check(report) → located/not` |
| 成本记账（ledger） | 每 call token/角色/秒 → frontier $ | `cost(rows, prices)` |
| 结果产出 | final patch（编码）/ 答案 + 证据（搜索） | `answer(question, …)` |

### 依赖方向

`主循环 → relay → {frontier, SLM}`；`主循环 → 子代理（SLM）→ 报告 → 主循环`；`ledger ← relay 每次调用`。frontier 是唯一决策者（委派什么、信不信报告）；SLM 被动执行子任务，不回写主上下文。

### 数据结构

- `role`：`frontier | slm`（按模型名判定）。
- `usage row`：`role / model / input_tokens / cached_input_tokens / output_tokens / seconds`。
- `brief`：委派指令文本（Table 4 统计 45/130 词）。
- `report`：`answer + evidences + confidence`（search 子代理产物）。
- `result`：`answer / frontier_calls / frontier_*_tokens / seconds / delegations / slm_calls / actions`。

### 扩展点

- **frontier 模型**：任意说 Anthropic Messages API / OpenAI Responses 的模型（drop-in）。
- **SLM 模型**：任意 vLLM 可服务的模型（27B 工作站 GPU / 2B 笔记本）。
- **工具集**：编码沿用 Claude Code 默认工具；搜索沿用 AREX-Turbo 四工具（可换）。
- **定价**：frontier/SLM 单价均由调用方提供（成本公式固定）。
