# Pro-Router REVIEW.md — 架构审视（论文侧 + 代码侧 + 实现符合度）

> 审视范围：本轮**新补写** `architectures/pro-router/plan.md` + `views.md`（据论文）+ `code-4plus1.md`（据代码 `implementations/pro-router/`）。
> 结论汇总：**论文侧文档据 notes 补写（无编造）· 代码侧 4+1 视图据代码补写· 实现为「接入官方实现」的薄封装（非复现），verifier 算法与路由决策 100% 委托官方 `prorouter`。**
> 数据来源：`notes/2608.28726-Pro-Router.md`（论文精读）、`implementations/pro-router/`（代码，逐文件核实）、官方 `prorouter` 包（外部依赖，README 已实测）。

## 1. 论文侧审视：plan.md / views.md（本轮补写）

**结论：据 notes/2608.28726-Pro-Router.md 补写，忠于论文，分层正确，无编造。**

| 核对项 | plan.md/views.md 表述 | 与 notes 对照 | 判定 |
|---|---|---|---|
| 决策单元 | per-request，两段渐进（pre-scorer 引导 + verifier 决定） | notes「两段渐进」 | ✅ |
| 输入信号 | 4 特征 `[chosen_logprob, max_prob, neg_entropy(top-20), position_frac]` | notes 一致 | ✅ |
| 打分 | 2 层 transformer encoder → sigmoid 置信 `p` | notes 一致 | ✅ |
| 路由规则 | `p≥τ ship` 否则 `escalate`；τ 由 calibration 固定 | notes 一致（τ 未给公式，已注「存疑②」） | ✅ |
| 训练信号 | correctness（AUARC）+ pairwise（AUACC） | notes 一致 | ✅ |
| 质量口径 | AUROC + shipping accuracy + PGR | notes 引原文一致 | ✅ |
| 成本口径 | 论文未定义货币成本（成本轴缺位） | notes「成本轴缺位」 | ✅ |
| 延迟口径 | 四类（信号/端到端/吞吐/RTT），独立轴 | notes 一致 | ✅ |
| 拓扑 | 边缘-云端两层、多模态（无设备层） | notes 一致 | ✅ |

分层符合定稿模板；`plan.md`/`views.md` 明确标注「据论文，不是据实现代码」。`plan.md` §1.6 已按论文 Eq.1 更正为「标量 gain 函数 G（吞吐导向的有效吞吐 req/s），非质量-成本-延迟效用；仍无货币成本轴」（见 §4 修复记录）。

## 2. 代码侧审视：code-4plus1.md（本轮补写）

**结论：据代码逐文件核实补写。关键事实已如实标注——本仓库是「接入层」，verifier 算法本体不在本仓库。**

| code-4plus1.md 引用 | 实际代码 | 判定 |
|---|---|---|
| `contract.py` N_FEATURES=4(27)/FEATURE_NAMES(28)/from_token_logprobs(36)/from_openai(66)/validate_features(119) | 匹配 | ✅ |
| `contract.py` threshold_for_ship_rate(133)/threshold_for_accuracy(140)/threshold_for_loss(161)/auroc(176)/report(196) | 匹配 | ✅ |
| `adapter.py` is_available(25)/get_prorouter(30)/route(42)/to_bench_result(68) | 匹配 | ✅ |
| `offline.py` _DEMO(21)/_fake_logprobs(35)/run_demo(75)/main(92) | 匹配 | ✅ |
| `__init__.py` 公共 API、`__version__`(25) | 匹配 | ✅ |

开发视图（4 模块 / 依赖 numpy / 3 测试文件 / 24 单测）与 `pyproject.toml`、`README.md` 第七节一致。进程/物理视图已如实标注「官方 `prorouter.Verifier`/`Router` 为外部依赖」（`adapter.py:59-63` 惰性 import + `from_pretrained()`）。

## 3. 实现是否符合架构方案（本组首次覆盖，非 IMPLEMENTATION_AUDIT.md 范围）

**结论：接入层忠实委托官方实现（非论文复现）。算法层 fidel 由官方代码保证、契约层与官方逐位对拍；本环境实测边界清晰，无伪造。**

### 架构映射（论文成分 → 本地/官方实现）

| 论文成分 | 实现位置 | 判定 |
|---|---|---|
| verifier 4 特征 | 本地 `contract.py` 逐行移植 + 官方 `prorouter/features.py` | ✅ 逐位对拍（`tests/test_adapter.py:37`） |
| 2 层 transformer → sigmoid `p` | 官方 `prorouter/model.py`+`_nn.py`+`verifier.py`（**不在本仓库**） | ✅ 委托官方（`adapter.py:59-63`） |
| `p≥τ ship` 否则 escalate | 官方 `prorouter/router.py::Router.chat` | ✅ 委托官方（`adapter.py:59-65`） |
| τ 校准（ship-rate/min-acc/max-loss） | 本地 `contract.py` 移植 + 官方 `prorouter/calibrate.py` | ✅ 逐位对拍（`tests/test_adapter.py:78`） |
| 质量报报告（AUROC/ship-rate/准确率） | 本地 `contract.py::report(196)` + `auroc(176)` | ✅ |
| pre-scorer | 官方 `prorouter/prescorer.py`（需 scikit-learn；serving 侧） | ⚠️ 本仓库 adapter **未接入** |
| 自适应 serving（EMA/批量/KV 准入） | 官方 `prorouter/serving/`（需 Ray+vllm+GPU） | ⚠️ 未实测 |

### gap / 偏差 / 风险

1. **pre-scorer 未接入本仓库 adapter**：论文的两段渐进之一，本仓库 `route`（`adapter.py:42`）直接走 verifier 路由，pre-scorer 只存在于官方 serving/train 侧、且 `to_bench_result` 仅透传 `prescore` 字段（`adapter.py:84`）。→ 不影响 verifier 决策（论文本就「只排序不决定」），但「渐进两段」在本仓库只演示了 verifier 一段。
2. **train / serving 未实测**：本环境无 Ray/GPU，官方 `prorouter.train`（torch）与 `prorouter.serving`（Ray+vllm）未运行；已实测 = CPU demo + NumPy verifier 推理 + 官方 CPU 单测 20 passed（README §〇/§六第 3 条）。→ 真实端到端延迟/吞吐/RTT/PGR 需在 Ray+vllm+GPU 上回填。
3. **verifier 权重不可迁移**：释出权重只训于 Qwen2.5-VL-7B，换小模型须重新 `calibrate()`/`train.fit()`（README §六第 2 条，官方 README 原文 "Scores and thresholds do not transfer"）。
4. **demo 合成数据**：`offline.py` 用 stand-in 后端 + 合成 log-probs（`offline.py:35`），只展示路由流程，不代表真实准确率（README §六第 4 条，已诚实标注）。
5. **成本轴缺位（论文本身缺失，非实现缺陷）**：路由决策不计算成本/延迟（`adapter.py:74-75` docstring），DeviceRouterBench 需成本轴时 Pro-Router 降级为「质量-延迟-吞吐」（README §五）。

**建议**（本轮不改）：① 如需还原「两段渐进」，在 adapter 增加可选 pre-scorer 注入点（官方 `prorouter/prescorer`）；② 成本/延迟轴由 bench 侧用 `RouteResult.small_latency_s/large_latency_s` + token 计数回填；③ Ray+vllm+GPU 环境回填 serving/train 与真实 PGR。

## 4. 修复记录（据 VERIFY.md 终核 P1/P3）

> 上一轮 REVIEW §1 对「论文未给统一标量目标函数」的「诚实标注」背书，经 `VERIFY.md` 终核（P1）判为文档偏离论文，本记录撤销该背书并更正；P3 的 RTT 吞吐保留分档一并回填。

1. **P1 目标函数（文档偏离论文，已更正）**：论文 §Problem Formulation 式(1) 实际给出标量 gain 函数 `G=ΣηL·L + ΣηS·S·s(a−λ(1−a))`（吞吐导向，单位为有效吞吐 req/s），非「质量-成本-延迟」效用式。`plan.md` §1.6 原「论文未给统一标量目标函数」已更正；本 REVIEW 原「诚实标注」背书撤销。「无货币成本轴」结论不变（VERIFY P2 仍成立，λ 为抽象错误罚、无 $ 单位）。
2. **P3 RTT 吞吐保留分档（轻微偏离，已回填）**：`plan.md` 延迟口径与 `notes/2608.28726-Pro-Router.md:7` 原合并为「90–96%」，丢失 200ms 档上界；已回填分档——200ms 保留 90–95%、1000ms 保留 90–96%（论文原文 "keeps 90 to 95% of its un-delayed throughput at 200 ms and 90 to 96% even at 1000 ms across the three models"）。