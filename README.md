# 模型路由算法 · 论文实现基线（端边云 + 端端）

> 本目录用 git 单独管理「最近半年模型路由算法最出名的论文及其实现」的调研结果，作为后续**实现 + 帕累托评测**的对比基线。

## 1. 目的与范围

- **目标**：梳理 2026 年（重点 2026-06 之后的「最近半年」，少数 2026 上半年高相关论文一并收录并标注）模型路由方向最有影响力的论文及其可复现实现。
- **两条评测主线**（对应两个参考仓库）：
  - **端边云模型路由**（edge → cloud，参考 `edge-router` 的「端云层」、`AgentRouter` 的「设备→云」）：关注 **质量-成本-延迟** 三维帕累托前沿。
  - **端端模型路由**（edge → edge，参考 `edge-router` 的「端端层」）：关注 **质量-延迟** 二维帕累托前沿。
- **等价性假设（用户明确）**：端端路由最终上云需要询问用户，因此端边云与端端在「最终表现」上应当收敛；评测时两者共用同一套质量/延迟标尺，端边云额外多一个成本维度。

## 2. 调研口径与核实方式

- **来源**：arXiv API（`export.arxiv.org/api/query?id_list=…`）逐条核实标题/日期/作者/摘要/会议；代码链接以论文摘要与 arXiv comment 中公开的为准。
- **起始清单**：参考仓库 `AgentRouter/docs/模型路由·2026最新论文清单.md`（该清单为人工筛选的「最相关」子集，检索口径 `LLM + model routing / router + cascade / agent routing RL / agentic routing`，时间窗 2026-01-01 → 2026-11-10）。
- **web_search 工具当前不可用**（DeepSeek Search API 返回 HTTP 402 余额不足），故检索以 arXiv API + GitHub（API 限流时用 shields.io 徽章与 HTML 页面）完成。

## 3. 关键结论（一句话版）

1. **RL 直优已成熟**：`RLCascadeRouter`（2608.15817）跳过独立质量估计器、直接以轨迹回报优化「性能-成本」目标，且能泛化到未见过的模型。
2. **device-cloud step 级路由有完整配方**：`Hera`（2605.24598）用「IL 冷启动 + cost-aware RL」做每一步的端/云选择，是最接近本项目端边云场景的基线。
3. **理论上限可测**：`When Does Combining Language Models Help?`（2606.27288）给出「共失败率 β」上限——训练路由器前就能算最大收益。
4. **切换成本可被工程压低**：`CacheBridge`（2609.00891）/`Unified AI Gateway`（2609.06940）给出跨模型 KV 传输与「路由+KV+执行位置」联合管理。
5. **升级（escalation）信号普遍会自欺**：`Evaluating Escalation Signals`（2610.07354）等一组论文实测「难度即可伪装成有效信号、AUROC≈0.5 不优于随机」。
6. **端端（device→device）专门论文稀少**：几乎被 device-cloud / 协同推理（Hera、Floe、ConsRoute）覆盖，是本方向的空白，也是本项目端端层（Wilson/共识）的差异化点。

## 4. 文件索引

| 文件 | 内容 |
|---|---|
| `PAPERS.md` | 已核实论文清单（分层 + 与端边云/端端映射） |
| `IMPLEMENTATIONS.md` | 各论文的代码/实现链接与可复现状态 |