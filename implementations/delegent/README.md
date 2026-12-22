# Delegent（arXiv:2611.33098）— 接入官方实现

> 论文：*Delegent: A Multi-Agent Harness That Reduces Cost without Sacrificing Performance*
> （Gu & Lin，University of Waterloo，https://arxiv.org/abs/2611.33098）。
> 官方实现：https://github.com/castorini/delegent （Apache-2.0，Python）。
> 本目录是**接入官方实现**（不做论文复现、不本地重写算法）。harness 的全部逻辑
> （search 循环、relay、Delegate 子代理、evidence check、BM25、frontier/SLM 后端）委托给
> 官方 `delegent` 包；本目录只补「契约层 + 薄封装 adapter + 离线 demo + 单测」。

## 〇、官方代码可安装/可运行（已实测，2026-12-22）

按工单要求先验证官方代码可安装运行。本环境（Windows + Python 3.12，无 GPU）实测结果：

| 步骤 | 命令 | 结果 |
|---|---|---|
| 依赖 | `pyproject.toml` 仅 `requests>=2.31` + `numpy>=1.24`（`test` 额外 `pytest>=8`） | ✅ 本环境 requests 2.34.2 / numpy 2.5.5 / pytest 8.4.2 |
| 安装 | `pip install -e ".[test]"`（setuptools>=77，本环境 84.2.1） | ✅ 可安装（纯 Python，无编译） |
| 离线单测 | `python -m pytest`（官方仓库，fake model servers） | ✅ **24 passed, 1 failed**（见下） |
| demo：索引 | `delegent index --corpus samples/search --out index/` | ✅ `5 documents … done`（BM25，离线） |
| demo：成本 | `delegent cost usage.jsonl --prices gpt-6.1-sol=2,0.10,10` | ✅ `1 frontier calls, 1 SLM calls, frontier cost $0.485` |
| demo：端到端 harness | scripted frontier + SLM 跑官方 search 循环 | ✅ 委派 1 个 subtask → 答案 → ledger 角色 `[frontier, slm, frontier]` |

> 唯一的失败是 `tests/test_install.py::test_install_with_search`：它把一个 POSIX shell 脚本
> （`#!/bin/sh`）当作 fake `claude` 二进制交给 `delegent install claude`，Windows 的
> `CreateProcess` 无法直接执行 shell 脚本（`WinError 193: 不是有效的 Win32 应用程序`）。
> 官方 README 明言 *"Delegent runs on Linux and macOS."*——`install claude/codex` 是绑定
> 真实 Claude Code / Codex 的集成路径，本环境无 Claude Code；在支持的 Linux/macOS 上该测试
> 通过。**这是平台差异，不是 Delegent 代码缺陷。**

## 一、算法要点（对应论文，逐项引官方实现）

Delegent 是**端-云多智能体 harness**：云端 frontier 模型主导每个任务，把「易 legwork 子任务」
（查代码、跑测试、搜语料）委派给本地 GPU 上的 SLM 子代理；frontier 独自产出最终答案，任何
SLM 输出都先经 frontier 读核。**无 router、无模型被训练**，两模型可自由替换。委派的是
「子任务」而非「整任务」，区别于 FrugalGPT/RouteLLM 的整任务路由。

```
用户 ─▶ 主循环(frontier, 云) ─┬─ 每次主循环调用 ─▶ frontier API（GPT-6.1-Sol / Claude）
                              └─ 委派 subtask ─▶ SLM 子代理(本地 vLLM) ─▶ 短报告(经 evidence check)
                                    （SLM 永不自行作答；同回合多个 subtask 并行、各新上下文）
```

对应关系（论文符号 → 官方实现位置，均来自官方 README / 源码）：

| 论文 | 内容 | 官方实现 |
|---|---|---|
| §1/§3 relay | 「主循环→frontier、子任务→SLM」的按角色路由 | `relay.py::Relay.role`（`frontier if model==frontier_model else slm`） |
| §3 Cost | `cost = $2·T_in^uncached + $0.10·T_in^cached + $10·T_out`（$/百万 token） | `ledger.py::cost`（`DEFAULT_PRICES={'gpt-6.1-sol':(2.0,0.10,10.0)}`） |
| §3 Metrics | `Latency is wall-clock time per task.` | `ledger.py` 每行 `seconds`；`agent.py` 结果 `seconds` |
| search | search/get_document + `Delegate` + evidence check | `agent.py` / `delegate.py`（`run_subagent` / `evidence_check`） |
| 本地语料 | `delegent index` 建 BM25 | `bm25.py::build`（k1=0.9, b=0.4, Anserini 默认） |
| SLM | vLLM replica、conversation pinning、window clamp | `slm.py::SLM` |
| frontier | OpenAI Responses（Anthropic 转译）/ Anthropic | `frontier.py` |

## 二、依赖

| 能力 | 依赖 | 本环境 |
|---|---|---|
| **契约级**（`contract.py`：成本/角色/usage 口径） | **仅标准库** | ✅ 无第三方依赖 |
| 完整 harness（search 循环 + relay + demo） | 官方 `delegent`：`requests>=2.31`、`numpy>=1.24` | ✅ 2.34.2 / 2.5.5 |
| 离线单测 | `pytest` | ✅ 8.4.2 |
| 真实 SLM（论文管线） | vLLM + 本地 GPU（Qwen3.8-27B-FP8 / MiniCPM5-2B） | ❌ 未实测（无 GPU） |
| 真实 frontier | `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | ❌ 未实测（不付费） |
| 编码（`delegent claude`） | Claude Code（`claude` on PATH） | ❌ 未实测（无 Claude Code） |

安装官方实现（pip 依赖仅 requests + numpy）：

```bash
pip install "delegent @ git+https://github.com/castorini/delegent"
# 或从源码: pip install -e ".[test]" && pytest
```

本目录 adapter 安装（可选，契约级零依赖；`[official]` 拉官方包，`[test]` 拉 pytest）：

```bash
pip install -e "./implementations/delegent[official,test]"
```

## 三、demo 命令

官方离线 demo（无 GPU、无 API key、无网络）：

```bash
pip install git+https://github.com/castorini/delegent
delegent index --corpus samples/search --out index/          # BM25 索引（离线）
delegent cost usage.jsonl --prices gpt-6.1-sol=2,0.10,10     # 从 ledger 算 frontier 成本（离线）
```

本目录离线 demo（scripted 前端/SLM + 官方 search 循环，跑完整「委派 → 答案 → 成本/延迟」）：

```bash
cd implementations/delegent
python -m pytest -q                                      # 单测（契约级 + 官方对拍）
python -m delegent_harness.offline                       # 离线端-云 harness demo
```

> 必须以模块方式运行（`python -m …`）：官方 `bm25.build` 用 `multiprocessing`，Windows 下
> `python -c "from … import main; main()"` 会因 spawn 重导入 stdin 失败。

指向真实 vLLM + frontier API（论文原版用法，需 GPU/API key）：

```bash
vllm serve Qwen/Qwen3.8-27B-FP8 --served-model-name Qwen3.8-27B-FP8 --max-model-len 131072 \
  --kv-cache-dtype fp8 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
export OPENAI_API_KEY=...
delegent search --frontier gpt-6.1-sol --slm http://localhost:8000 --slm-model Qwen3.8-27B-FP8 \
  --corpus local --corpus-root docs/ --index index/ --questions questions.jsonl --out runs/local
```

## 四、输入输出契约

**输入**：一个任务/问题（编码=仓库 issue；搜索=JSONL 的 `id`+`question`）+ 云端 frontier
（API）+ 本地 SLM（vLLM）+（搜索时）语料。

**输出**（官方 `agent.py::answer`，搜索循环单题）：

```python
from delegent_harness.adapter import answer
raw = answer(question, frontier, corpus, delegate, ledger=ledger, frontier_model="gpt-x")
# raw = {"answer": ..., "frontier_calls": ..., "frontier_input_tokens": ...,
#        "frontier_cached_tokens": ..., "frontier_output_tokens": ...,
#        "seconds": ..., "delegations": [...], "slm_calls": ..., "actions": [...]}
```

本 adapter 的统一映射（`delegent_harness/adapter.py::to_bench_result`）：

```python
from delegent_harness.adapter import to_bench_result
bench = to_bench_result(raw, prices={"gpt-x": (2.0, 0.10, 10.0)})
# {"answer": ..., "quality_label": None,           # 质量二值由 bench 侧回填
#  "frontier_cost_usd": 0.00088,                   # 纯货币 $/token（含 prompt caching）
#  "frontier_calls": 2, "slm_calls": 2,
#  "wall_clock_seconds": 12.3,                     # 延迟独立报告，不进成本
#  "n_delegations": 1, "delegations": [...]}
```

`delegent claude` 结束会在 stderr 打一行 `N frontier calls, M SLM calls, frontier cost $X.XXX`
（`cli.py::summary`）。

## 五、成本/延迟口径与 DeviceRouterBench 映射

口径判定与 `notes/2611.33098-Delegent.md`、`成本延迟口径辨析.md` 一致（精确引原文）：

- **质量**：§3 Metrics *"A coding task is resolved if the final patch passes the task's hidden
  tests. A search answer is graded against the gold answer by GPT-6.1-Sol …"* → **任务成功率
  （Solved，二值）**：编码=隐藏测试通过，搜索=LLM-as-judge 对金标判分。主张是「no loss in
  task performance」的 **parity**，不主张增益。
- **成本**：§1 *"By cost, we mean what the frontier model is charged, with prompt caching taken
  into account."*；§3 Cost 式 `cost = $2·T_in^uncached + $0.10·T_in^cached + $10·T_out`（T 为
  百万 token，output 含 reasoning tokens）→ **纯货币 $/token**（frontier API token 计费，
  含 prompt caching），**非**算力/能耗/内存口径。SLM 另按 Chutes API 定价（$0.039/M 输入、
  $1.25/M 输出），仅编码定价、搜索未量化（见 §六）。
- **延迟**：**(A) 独立轴（仅报告，非目标、非成本成分）**。§3 Metrics *"Latency is wall-clock
  time per task."*；§4/§7 delegation 使任务**变慢约 2×**（short coding tasks median）。延迟是
  实测副作用，不进成本公式、不进帕累托前沿。
- **端边云/帕累托维度**：**端-云协作**（本地/on-device SLM + 云端 frontier，多智能体
  harness）；帕累托 = **质量(task 成功率) × 成本($/token frontier cost) 2D**，延迟仅报告不入前沿。

**DeviceRouterBench 映射**：

| bench 需求 | Delegent 供给 | 说明 |
|---|---|---|
| 端-云多智能体 harness 基线 | ✅ 原生（本地 SLM + 云端 frontier，subtask 级委派） | 本目录的接入目标 |
| 质量轴（task solved，二值） | ⚠️ `answer` 文本产出，`quality_label` 留空 | 需 bench 侧用隐藏测试（编码）/ judge（搜索）回填 |
| 成本轴（货币 $/token） | ✅ `ledger.cost` 原生给出 frontier $（含 prompt caching） | `summarize_ledger` 聚合 |
| 延迟轴（wall-clock/任务） | ✅ ledger 每行 `seconds` + 结果 `seconds` | 独立报告，**不进成本**，bench 侧按每步 seconds 对齐 |
| 「每查询选模型」的经典路由信号 | ❌ **不适用** | Delegent 无 learned router、无阈值、无 logprob 信号；端/云指派按**角色**确定性完成（见 §六） |

## 六、fidelity 边界（务必阅读）

1. **非经典成本-延迟路由器（最关键）**：Delegent **不是**「给定 query 选 edge/cloud 使
   成本-延迟帕累托最优」的路由器。它没有学得的 router、没有阈值、没有质量/成本预测信号；
   「端/云指派」是**确定性按角色**（主循环命名 frontier 模型→云，其余一切调用→SLM/端，
   `relay.py::Relay.role`）。真正决定「委派什么」的是 frontier 模型**自主**发出的 subtask
   决策（不可离线复现、依赖真实 frontier 推理）。因此 DeviceRouterBench 应把它作为
   **端-云多智能体 harness 基线**，而非与 RouteLLM/ConsRoute 等「模型级路由算法」同组对比。
2. **延迟独立报告、且 delegation 变慢**：论文明确 delegation 使任务变慢（median 约 2×）。
   延迟是**独立报告轴**（wall-clock per task），既非优化目标也非成本成分；追求「低延迟」
   的基准上 Delegent 反而更慢，这是设计使然，不是实现 bug。
3. **成本是纯货币、不含延迟**：成本公式逐字为 token×单价（$2/$0.10/$10 per M token），
   **无 latency/delay/RTT/time 作成本字眼**。切勿把 latency 折进成本。
4. **质量主张是 parity，不是增益**：论文核心主张「no loss in task performance」；报告里
   「cost −67%」是 frontier 成本相对「frontier 单独跑」的降幅，质量维持（不是提升）。
5. **离线 demo 是 scripted 替身**：`offline.py` 与官方 `tests/test_search.py` 用 fake
   frontier/SLM（scripted SSE + 假工具调用），只展示「委派→检索→报告→答案」流程与口径，
   **不代表真实准确率或论文数值**。
6. **未实测运行的部分需回填**：本环境无 GPU / API key / Claude Code，`delegent claude`（编码）、
   真实 vLLM SLM、真实 frontier API 均**未实测**；已实测的是官方 CPU 单测（24 passed）、
   `delegent index` / `delegent cost` / 离线 search harness。真实端到端成本/延迟需在
   GPU + vLLM + frontier API 上回填。
7. **SLM 自身成本未量化**：论文只对编码按 Chutes API 折算 SLM（$0.039/M 输入、$1.25/M 输出），
   搜索无 per-call token 计数故未量化；官方 `DEFAULT_PRICES` 只含 frontier。本目录 `slm_cost`
   只把 SLM ledger 行交给同一公式、价格由调用方提供，不发明口径。

**因此：本接入的数值（demo 答案、frontier $、角色序列）只用于验证「官方代码可跑 + 契约正确
+ 与官方逐位一致」，不得当作论文在 SWE-bench/DeepSWE/BrowseComp-Plus 等真实 benchmark 上的
复现结论。**

## 七、目录结构

```
implementations/delegent/
├── pyproject.toml          # 包 delegent-harness；契约级零依赖；[official] 官方包；[test] pytest
├── README.md               # 本说明
├── conftest.py             # 让 delegent_harness 可被 pytest 导入
├── delegent_harness/
│   ├── __init__.py         # 公共 API
│   ├── contract.py         # 成本公式 + 角色指派 + usage 归一化（逐行移植官方 ledger/relay，非算法）
│   ├── adapter.py          # 官方 delegent 薄封装 + DeviceRouterBench 结果映射
│   └── offline.py          # 离线 demo（scripted 前端/SLM + 官方 search 循环）
└── tests/
    ├── test_contract.py    # 契约级单测（离线、无官方依赖，始终运行）
    ├── test_adapter.py     # 官方对拍 + 映射/聚合（importorskip delegent）
    └── test_offline.py     # 离线 demo 流程（importorskip delegent）
```

依赖：契约级仅标准库；完整 harness 需官方 `delegent`（pip 仅 requests + numpy）。