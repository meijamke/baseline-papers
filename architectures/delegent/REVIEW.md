# Delegent 架构审视 REVIEW.md（据论文 · 据代码）

> 本文件为 issue #86 组③「pace / rsi-router / delegent」的第 3 步产出：逐项对照 `plan.md`/`views.md`（据论文）与 `implementations/delegent/`（据代码）。
> **本轮只列 gap、不改代码。** 结论 = 符合 / 部分符合 / 不符合；每条给证据（`文件:行号/函数`）+ 建议。
> Delegent **有官方实现**（github.com/castorini/delegent，正文明文给出）；本目录是「接入官方实现」+ 契约/适配层，不做论文复现、不重写算法（`README.md:5-8`）。

## 总评

**结论：符合（契约/口径层）；部分符合（端到端整体）。** 论文的**算法成分**（按角色 relay、frontier 独产最终答案、只回流最终报告、证据校验、prompt caching、cost 式、latency 独立报告）全部**原生存在于官方 `delegent` 包**，本目录的 `contract.py` 逐行移植了 cost/role/normalize_usage 三块口径逻辑并与其一致；但真实端到端（真实 frontier API + 真实 vLLM SLM + 编码 `delegent claude`）在本环境**未实测**，离线 demo 用 scripted 替身只演示管线流程，不产生论文数值。

## 符合项（契约/口径与官方一致）

| 论文成分 | 证据 | 判定 |
|---|---|---|
| cost 式 §3 `$2·T_unc + $0.10·T_cached + $10·T_out`（$/百万 token，含 reasoning） | `contract.py:30` `DEFAULT_PRICES={"gpt-6.1-sol":(2.0,0.10,10.0)}`；`cost`(`contract.py:61-62`) | ✅ 一致 |
| 「By cost, we mean what the frontier model is charged」 | `frontier_cost`（`contract.py:66`）只对 `role=="frontier"` 行按公式计费 | ✅ 一致 |
| 按角色路由 §2（主循环→frontier、子代理/辅助→SLM） | `role`(`contract.py:113-127`)：`frontier if model==frontier_model else slm` | ✅ 一致（逐行移植官方 `Relay.role`） |
| prompt caching 记账 | `normalize_usage`(`contract.py:87-107`)：`cached_input_tokens` 是 `input_tokens` 子集 | ✅ 一致 |
| latency = wall-clock per task、独立报告、不进成本 | `to_bench_result` 只透传 `seconds → wall_clock_seconds`（`adapter.py:92`），成本函数无 time 项（`contract.py:50-62`） | ✅ 一致 |
| 质量二值任务成功率（编码隐藏测试/搜索 judge） | `to_bench_result` `quality_label=None` 待 bench 回填（`adapter.py:83-84`） | ✅ 一致（口径） |
| SLM 成本只编码定价、搜索未量化（§7） | `slm_cost`(`contract.py:72-81`)：公式复用 + 价由调用方提供、缺价抛 `KeyError`，docstring 明言边界 | ✅ 一致（诚实标注） |
| 「无 router、无训练、两模型自由替换」 | 无任何 learned/router/阈值代码；`role` 只看模型名（`contract.py:113`） | ✅ 一致 |

## 降级项 / 未实测项（fidelity 边界，README §六 + §〇 已标注）

| 论文/官方 | 实现替代 / 状态 | 证据 |
|---|---|---|
| 真实 frontier（GPT-6.1-Sol / Claude Opus 5.5） | `_ScriptedFrontier`（scripted SSE） | `offline.py:56-73` |
| 真实 SLM（vLLM + 本地 GPU） | `_ScriptedSLM`（scripted 工具调用） | `offline.py:36-53` |
| 编码路径 `delegent claude`（需 Claude Code） | 未实测（本环境无 Claude Code） | `README.md:64/190` |
| 真实 vLLM / frontier API 端到端 | 未实测（无 GPU / API key） | `README.md:63-64` |
| 官方单测 100% 通过 | `tests/test_install.py::test_install_with_search` 在 Windows 与平台失败（shell 脚本不可直接执行），其余 24 passed | `README.md:23-28` |

## gap / 偏差 / 风险

1. **真实端到端未实测（最实质）**：论文的 67%/59% 成本降幅与「no loss」质量主张，依赖真实 frontier 推理 + vLLM SLM 在 SWE-bench/DeepSWE/BrowseComp-Plus 上的真实运行；本环境无 GPU/API key/Claude Code，只验证了官方代码可安装可跑（24 passed）+ 离线 search harness。→ 风险：任何「成本降幅/质量 parity」数值都**不能**从本接入得出，须在 GPU+vLLM+API 上回填（README §六第 6 条）。
2. **委派「什么」不可离线复现**（README §六第 1 条）：端/云指派是**确定性按角色**（`contract.py:113`），但「委派哪个 subtask」由 frontier 模型**自主**判断（依赖真实推理），本层无法模拟；这是「harness 基线」而非「模型级路由器」的本质。
3. **质量标签未闭环**：`quality_label=None`（`adapter.py:84`）需 bench 侧用隐藏测试（编码）/ judge（搜索）回填，才能还原论文「Solved」二值口径。
4. **SLM 成本口径显式留白**：`slm_cost`（`contract.py:72`）只是公式复用，论文只对编码按 Chutes 定价、搜索无 per-call token 计数；若不提供价格 `cost`/`slm_cost` 抛 `KeyError`（`contract.py:59,81`）——这是有意防错价，非缺陷，但接真实管线时须补价格。
5. **Windows 平台差异**（README §〇）：官方 README 明言 *"Delegent runs on Linux and macOS"*，`test_install_with_search` 在 Windows 失败是平台差异，非 Delegent 代码缺陷；真实部署须 Linux/macOS。

## 建议（本轮不改）

- DeviceRouterBench 应把 Delegent 作为**端-云多智能体 harness 基线**（非 RouteLLM/ConsRoute 同组的「每查询选模型」路由器），并显式区分「frontier cost」与「含 SLM 的总 cost」两口径（README §五映射表）。
- 真实数值回填路径：Linux/macOS + GPU + vLLM（Qwen3.8-27B-FP8）+ frontier API key，跑 `delegent search`（搜索）与 `delegent claude`（编码，需 Claude Code），再用 `summarize_ledger`（`adapter.py:109`）汇总裁剪成本与延迟。