# Pro-Router（arXiv:2608.28726）— 接入官方实现

> 论文：*Pro-Router: Token-Aware Progressive Model Routing with Adaptive Edge-Cloud Collaboration for Efficient Multimodal LLM Inference*（AAAI'27，https://arxiv.org/abs/2608.28726）。
> 官方实现：https://github.com/xinyuangui2/pro-router（Apache-2.0）。
> 本目录是**接入官方实现**（不做论文复现，不本地重写算法）。学得的 verifier（67,329 参数 2 层 transformer）与路由决策全部委托给官方 `prorouter` 包；本目录只补「契约层 + 薄封装 adapter + 离线 demo + 单测」。

## 〇、官方代码可安装/可运行（已实测，2026-12-22）

按工单要求先验证官方代码可安装运行，本环境实测结果（无 GPU）：

| 步骤 | 命令 | 结果 |
|---|---|---|
| 安装（仅 NumPy） | `pip install -e .`（官方 `pro-router` 仓库） | ✅ `Successfully installed prorouter-0.2.0`（numpy 2.5.5） |
| demo（无 GPU/网络） | `python -m prorouter.cli demo` | ✅ 8 问 → **5 ship / 3 escalate**，verifier `67,329 parameters, threshold≈0.308` |
| 官方单测 | `pytest tests/`（官方仓库） | ✅ **20 passed**（含 `test_verifier_matches_torch`：NumPy 前向 vs PyTorch 逐位对拍） |

> train 需 `prorouter[train]`（torch）；prescorer 需 `prorouter[prescorer]`（scikit-learn+scipy）；
> serving 需 `prorouter[serving]`（Ray + `vllm==0.19.1` + GPU）。**本环境无 Ray/GPU，train 与 serving 未实测运行**（见 §五 回填）。

## 一、算法要点（对应论文，逐项引官方实现）

Pro-Router 是**边缘-云端两层、多模态**渐进路由：请求先给边缘小模型，读其解码的 per-token log-probs，由 verifier 打分，达标 `ship`（小模型答案），否则 `escalate` 到云端大模型。

```
request ─▶ 小模型(边缘) ─▶ verifier(读 logprobs) ─┬─ score ≥ τ ─▶ ship（返回小模型答案）
                                                  └─ score < τ ─▶ escalate（大模型重答）
```

- **token-aware verifier**：读每 token 4 个特征 `[chosen_logprob, max_prob, neg_entropy(top-20), position_frac]` → 2 层 transformer → sigmoid → `P(答案正确)`。推理为**纯 NumPy**（官方 `prorouter/model.py` + `prorouter/_nn.py` + `prorouter/verifier.py`），无第二模型、无额外生成、无 GPU，短答案约 1ms。
- **预打分器 pre-scorer**（可选，官方 `prorouter/prescorer.py`）：TF-IDF+图像数+长度 logistic 回归，只排序/引导、不决定。
- **serving 管线**（官方 `prorouter/serving`，论文原版）：Ray actor 分节点、pre-scorer 排序缓冲、按实测吞吐批量派发、KV-cache 占用准入控制。

对应关系（论文符号 → 官方实现位置，均来自官方 README / 源码）：

| 论文 | 内容 | 官方实现 |
|---|---|---|
| 式（正文） | verifier 4 特征 `[chosen_logprob, max_prob, neg_entropy, position_frac]` | `prorouter/features.py` |
| 式（正文） | 2 层 transformer → sigmoid 置信 `p` | `prorouter/model.py`（`TransformerSeq`）+ `prorouter/_nn.py`（NumPy 前向） |
| 式（正文） | `p ≥ τ` ship 否则 escalate | `prorouter/router.py`（`Router.chat`） |
| τ 校准 | ship-rate / min-accuracy / max-loss 阈值拣选 | `prorouter/calibrate.py` |
| 自适应 serving | EMA 吞吐 + 双缓冲 + KV 准入 | `prorouter/serving/` |

## 二、依赖

| 能力 | 依赖 | 本环境 |
|---|---|---|
| verifier 推理 + 路由 + demo（**离线可跑**） | **仅 NumPy**（`numpy>=1.24`） | ✅ 2.5.5 |
| train（自训 verifier） | `torch>=2.1` | ✅ 2.14.1+cpu |
| prescorer | `scikit-learn>=1.3`, `scipy>=1.10` | ✅ 1.9.1 / 1.17.1 |
| serving（论文管线） | `ray[default]`, `vllm==0.19.1`, `transformers`, `Pillow`, `aiohttp` + **GPU** | ❌ 未实测 |

安装官方实现（pip 仅需 NumPy）：

```bash
pip install "prorouter @ git+https://github.com/xinyuangui2/pro-router"
# train 另加:  pip install "prorouter[train] @ git+https://github.com/xinyuangui2/pro-router"
# serving 另加: pip install "prorouter[serving] @ git+https://github.com/xinyuangui2/pro-router"
```

本目录 adapter 安装（可选，`numpy` + 官方包）：

```bash
pip install -e "./implementations/pro-router[official,test]"
```

## 三、demo 命令

官方 demo（无 GPU、无网络，内置 stand-in 模型 + 合成 log-probs）：

```bash
pip install git+https://github.com/xinyuangui2/pro-router
prorouter demo          # 8 问 → score/route/answer 表，5 ship / 3 escalate
```

本目录离线 demo（通过 adapter 公共 API 调官方 verifier，结果与官方 demo 逐位一致）：

```bash
cd implementations/pro-router
python -m pytest -q                      # 24 个单测（契约级离线可跑）
python -c "from pro_router.offline import main; main()"
```

指向真实 OpenAI 兼容端点（小模型必须返回 log-probs）：

```bash
prorouter chat "What is 17 * 23?" \
  --small-url http://localhost:8000/v1 --small-model Qwen/Qwen2.5-VL-7B-Instruct \
  --large-url http://localhost:8001/v1 --large-model Qwen/Qwen2.5-VL-72B-Instruct
```

## 四、输入输出契约

**输入**：多模态 prompt（文本 + 图像）+ 小模型解码返回的 per-token log-probs（请求 `logprobs=True, top_logprobs=20`）。

**输出**（官方 `prorouter/router.py::RouteResult`）：

```python
from prorouter import Router, Endpoint
router = Router(small=Endpoint("http://edge:8000/v1", "Qwen/Qwen2.5-VL-7B-Instruct"),
                large=Endpoint("http://cloud:8001/v1", "Qwen/Qwen2.5-VL-72B-Instruct"))
r = router.chat([{"role": "user", "content": [{"type": "text", "text": "..."},
                                              {"type": "image_url", "image_url": {"url": "..."}}]}])
r.text               # 返回的答案文本
r.tier               # "small"（ship）| "large"（escalate）
r.score              # verifier 分数 ∈ [0,1]：小模型答案正确的估计概率
r.threshold          # ship/escalate 阈值 τ
r.small_latency_s / r.large_latency_s   # 各段墙钟秒
router.ship_rate     # 已由小模型回答的比例
```

本 adapter 的统一映射（`pro_router/adapter.py::to_bench_result`）输出：

```python
{"selected_endpoint": tier, "tier": tier, "text": text, "score": score,
 "threshold": threshold, "escalated": bool, "prescore": prescore,
 "small_latency_s": ..., "large_latency_s": ...}
```

四特征构造已逐行移植到 `pro_router/contract.py`（`from_token_logprobs`/`from_openai`/`as_features`），供离线契约单测，并在官方包存在时逐位对拍（`tests/test_adapter.py`）。

## 五、成本/延迟口径与 DeviceRouterBench 映射

口径判定与 `notes/2608.28726-Pro-Router.md`、`成本延迟口径辨析.md` 一致（精确引原文）：

- **质量**：AUROC（路由信号区分好坏答案）+ shipping accuracy + **PGR** = `(acc_pipeline − acc_small) / (acc_large − acc_small)`（质量回收比例）。小模型 Qwen2.5-VL-7B 等，云端 Qwen2.5-VL-72B；15 个 benchmark（文本/单图/多图）。
- **成本**：**论文未定义货币成本（成本轴缺位）**——正文 "cost" 指计算开销/资源占用（设备容量 req/s、抢占 GPU 算力、侧模型大小）；"accuracy-cost frontier" 实为 PGR。**路由决策本身不计算任何成本/延迟**。
- **延迟**：独立轴（A），四类——路由信号时延（verifier 2–3ms vs scorer 47–119ms）、端到端 serving 时延(ms)、端到端吞吐(req/s)、网络时延鲁棒性（RTT 0/200/1000ms 吞吐保留 90–96%）。

**DeviceRouterBench 映射**：

| bench 需求 | Pro-Router 供给 | 说明 |
|---|---|---|
| 「多模态 + 边缘-云 + 官方代码」场景 | ✅ 原生支持（文本/单图/多图，两层边缘-云） | 本目录的接入目标 |
| 质量轴（AUROC / PGR / shipping acc） | ✅ `score` + `tier` + 校准报告 | bench 侧用 `report()` 算 |
| 延迟轴（路由信号 / 端到端 / 吞吐 / RTT） | ⚠️ `RouteResult` 带 `small/large_latency_s`，serving 侧有吞吐/RTT | 信号延迟 2–3ms 是论文值，需 bench 实测回填 |
| 成本轴（货币 $/token） | ❌ **缺位** | 论文未定义货币成本，bench 无法直接用 Pro-Router 提供成本轴 |

## 六、fidelity 边界（务必阅读）

1. **成本轴缺位（最关键）**：Pro-Router 的「帕累托」是质量×延迟×吞吐/资源，**没有货币成本轴**。标题/摘要的 "cost" 指计算开销/资源占用，正文无 `$/token` 定义。DeviceRouterBench 若需成本轴，Pro-Router 只能降级为「质量-延迟-吞吐」。
2. **verifier 权重只训于 Qwen2.5-VL-7B，不可迁移**：释出的 `Verifier.from_pretrained()` 权重（`prorouter/weights/qwen2.5-vl-7b.npz`）只在小模型 Qwen2.5-VL-7B-Instruct 的答案上训练，阈值按论文 benchmark 混合拟合。**换小模型 / prompt 风格 / 答案长度后分数与阈值均不迁移**，须 `calibrate()` 重拟合阈值或 `train.fit()` 自训（官方 README 原文：*Scores and thresholds do not transfer*）。
3. **未实测运行的需回填**：本环境无 Ray/GPU，`prorouter.train`（torch）与 `prorouter.serving`（Ray+vllm）**未实测**；已实测的是 CPU demo + NumPy verifier 推理 + 官方 CPU 单测（20 passed）。真实端到端延迟/吞吐/RTT 鲁棒与 PGR 需在 Ray+vllm+GPU 上回填。
4. **demo 是合成数据**：`prorouter demo` 与 `pro_router/offline.py` 用内置 stand-in 模型 + 合成 log-probs，只展示路由流程，**不代表真实准确率**。
5. **verifier 读 top-20 熵**：`neg_entropy` 列由 top-k 备选重归一化得到，官方按 `top_logprobs=20` 训练；换 `k` 会偏移熵列与分数（官方 `features.py` 原文）。

**因此：本接入的数值（demo 分数等）只用于验证「官方代码可跑 + 契约正确 + 与官方逐位一致」，不得当作论文在真实 benchmark 上的复现结论。**

## 七、目录结构

```
implementations/pro-router/
├── pyproject.toml          # 包 pro-router；deps=numpy；[official] 官方包；[test] pytest
├── README.md               # 本说明
├── conftest.py             # 让 pro_router 可被 pytest 导入
├── pro_router/
│   ├── __init__.py         # 公共 API
│   ├── contract.py         # 四特征 + 阈值/校准契约（逐行移植官方 features/calibrate，非算法）
│   ├── adapter.py          # 官方 prorouter 薄封装 + DeviceRouterBench 结果映射
│   └── offline.py          # 离线 demo（stand-in 后端 + 官方 verifier）
└── tests/
    ├── test_contract.py    # 契约级单测（离线、无官方依赖，始终运行）
    ├── test_adapter.py     # 官方对拍 + 路由/映射（importorskip prorouter）
    └── test_offline.py     # 离线 demo 流程（importorskip prorouter）
```

依赖仅 `numpy`（契约级）；完整路由需官方 `prorouter` 包（pip 仅 NumPy）。