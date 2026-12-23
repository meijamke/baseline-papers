# PACE（arXiv:2609.10372）离线参考实现

> Perceived-Latency-Aware Cascading Service Routing and Filler Control for
> QoE-Efficient Retrieval-Augmented Dialogue Serving

本目录实现 PACE 的**纯 Python、离线可跑**参考版本：输入「观测（请求 + 在线负载信号）+ 候选
endpoint 列表（映射为 L0 语义缓存 / L1 检索 / L2 纯 LLM 三级）」，输出「选中的服务级 / endpoint
+ 是否启动 filler + latency-aware 等待预算」。不依赖网络、真机、付费 API 或 GPU；路由逻辑本身
**无离线拟合参数**（论文明言 "no parameters are fitted offline"），给定相同输入与随机种子可复现同一层级选择。

## 1. 算法对应关系（论文 ↔ 代码）

论文符号与实现位置一一对应（原文见 `notes/2609.10372-PACE.md` 与 arXiv HTML，式号即正文编号）：

| 论文 | 内容 | 实现 |
|---|---|---|
| 式 (1) | `PTFR = t_emb + t_route + t_path`；`t_path≈0`(L0) / `∈[0.2,0.5]`s(L1) / `=TTFT∈[1,4]`s(L2) | `latency.py::path_latency` / `ptfr` |
| 式 (2) | `PL = min(t_f, t_i)`（filler 显示时），否则 `t_i` | `latency.py::perceived_latency` |
| 式 (3) | filler 覆盖 `cov(t_f, t_i)` | `latency.py::coverage` |
| 式 (4) | `min E[PL]` s.t. `E[Q]≥Q0, E[C]≤C0` | `latency.py::expected_pl` / `constraints_satisfied` |
| 式 (5) | TTFT EWMA `TTFT̂_n = TTFT̂_{n-1} + α(TTFT_n − TTFT̂_{n-1})`，`α=0.3`，冷启动 1.5 s | `load.py::LoadMonitor.observe_ttft` |
| 式 (6) | 负载指数 `λ = clip(0.7·z(TTFT̂) + 0.3·z(r))`；TTFT 锚 [1,4]s、速率锚 [0,8]req/s | `load.py::LoadMonitor.load_index` |
| 式 (7)/(8) | `θ = θ_hi − λ(θ_hi − θ_lo)`；cache∈[0.90,0.98]、direct∈[0.70,0.85] | `thresholds.py::adaptive_thresholds` |
| §III-C 门控 | 稳态 kill switch：rate 突变 / trailing-window rate CV>0.25 / \|Δλ\|>0.05，hold=10 窗，静态点 0.95/0.75 | `thresholds.py::SteadyStateGate` |
| 式 (9) | filler 启动 `s = 1[P(inst) ≤ 0.7]`，`P(inst)` 为最近 N=32 次中即时路径占比，冷启动 0.3 | `filler.py::FillerController.launch` |
| 式 (10) | 等待预算 `B = clip(0.8·TTFT̂ − t_elapsed, 0.2, 1.2)` | `filler.py::FillerController.budget` |
| 式 (11) | 波动感知缓存准入：volatile→TTL_v=3600s（或 reject）、stable→LRU/LFU | `cache.py::SemanticCache` |

三级级联决策（§III-B）：`cache_score ≥ θ_cache` → L0；否则 `retrieval_score ≥ θ_direct` → L1；
否则 L2。filler 是**投机性**的：先于路径结果启动，命中即时路径（L0/L1）即取消（`filler_shown` 仅
在 L2 成立，`filler_launched` 保留原始 `s`）。

## 2. 快速开始

```bash
cd implementations/pace
python -m pytest            # 36 个单测
python -m pace.cli          # 离线合成负载下的路由演示
```

```python
from pace import PaceRouter, RequestSignal, default_endpoints

router = PaceRouter()
eps = default_endpoints()  # L0 edge-cache / L1 edge-retrieval / L2 cloud-llm

d = router.route(
    RequestSignal(query="what is the price", cache_score=0.99, retrieval_score=0.5, elapsed_s=0.05),
    eps, now=10.0,
)
print(d.level.value, d.endpoint)      # cache edge-cache
print(d.filler_launched, d.waiting_budget_s, d.perceived_latency_s)
```

输入是「请求观测（query + cache/retrieval 分数 + 已耗时）+ 在线负载信号（TTFT、到达时间戳）+ 候选
endpoint 列表」，输出「选中 endpoint + filler 决策 + 预算」，与 DeviceRouterBench 的对接口径一致：
成本 = 每请求 token 数（由 bench 侧用定价映射为 $，见 `Endpoint.cost_tokens` 作为式 (4) 的约束项），
延迟 = PTFR/PL（式 (1)/(2) 的主目标，直接对齐 bench 的每步 seconds）。

## 3. Fidelity 边界（务必阅读）

本实现是**离线降级版**。路由阈值/负载指数/filler 决策（式 (5)–(11)）是论文部署启发式的**逐字转写**，
且无拟合参数，故这部分是**忠实复现**。以下三处输入离线拿不到，均为**可注入接口 + 合成替身，刻意降级、非伪造**：

1. **query 编码 / 语义相似度 / 检索分数**：论文用真实句子编码器 + 向量库 + 检索器，离线不可得。
   以 `ScoreProvider` 接口为注入点，默认 `HashingScoreProvider`（确定性 bag-of-token 哈希 + 余弦）。
   **它不理解语义**，只在词汇表面共现层面工作；要还原论文精度需注入真实编码器（实现
   `ScoreProvider.cache_similarity` / `retrieval_relevance` 即可，路由/阈值/filler 逻辑无需改动）。
2. **在线负载信号（TTFT、到达率）**：论文来自线上插桩。以 `LoadMonitor` 为注入点：外部把真实
   TTFT 采样（L2 完成后）与到达时间戳喂入即可；离线用 `data.py` 的合成时间序列/采样（`random.Random(seed)` 本地 RNG）。
3. **filler 模型与质量/成本**：真实 filler 是小型 LLM，`Filler.first_frame_time` 为注入点（默认
   `ConstantFiller(0.4)`，取论文 worked example "filler emitted at 0.4 s"）；质量 `Q`（LLM-as-judge）
   与成本 `C`（API token 计数）离线不可得，故**不计算真实 Q/C**，只保留式 (4) 的约束判定接口
   （`constraints_satisfied`）供 bench 侧注入真实值。

此外，论文**未公开代码**（正文无 GitHub/代码 URL），本实现为论文复现；波动分类器
`LexicalVolatilityClassifier` 是汽车销售领域的**一种**正则实例（`vol(q)→{stable,volatile}` 接口的默认实现），
跨域需替换词典。稳态门控的「窗口内变异系数」按窗口内分箱到达率序列的 CV 计算（§III-C 的 window CV，§IV-F 限定为 trailing-window **rate** CV；分箱粒度 `rate_bin_s=10s` 为实现选择，论文未给精确粒度）。

**因此：本实现的数值（分数/层级/延迟秒数）只用于验证路由决策结构与可复现性，不得当作论文在 CarQA 等真实 benchmark 上的复现结论。**

## 4. 可复现性

路由核心无任何随机性；随机只出现在**输入生成**（合成分数、合成负载），全部走 `random.Random(seed)`
本地实例，哈希用 `zlib.crc32`（确定性、不受 `hash()` 随机化影响），无全局随机状态。相同 `seed` +
相同输入序列 → 相同层级选择与 filler 决策（见 `tests/test_reproducibility.py`）。

## 5. 目录结构

```
implementations/pace/
├── pyproject.toml
├── README.md
├── pace/
│   ├── __init__.py    # 公共 API
│   ├── types.py       # Level / Endpoint / RequestSignal / RoutingDecision / Thresholds
│   ├── latency.py     # 式 (1)-(4)：PTFR / PL / coverage / 约束
│   ├── load.py        # 式 (5)-(6)：TTFT EWMA + 到达率窗口 + 负载指数
│   ├── thresholds.py  # 式 (7)-(8)：阈值调制 + 稳态门控
│   ├── filler.py      # 式 (9)-(10)：filler 启动 + 等待预算（可注入 filler 模型）
│   ├── scores.py      # ScoreProvider 接口 + HashingScoreProvider（离线替身）
│   ├── cache.py       # 式 (11)：波动感知缓存准入
│   ├── router.py      # PaceRouter：三级级联 + filler 联合决策
│   ├── data.py        # 合成 endpoint / 请求 / 负载（种子化）
│   └── cli.py         # 命令行演示
└── tests/
    ├── test_thresholds.py    # 负载指数 + 阈值调制 + 门控
    ├── test_router.py        # 三级级联选择 + endpoint 映射 + PTFR/PL
    ├── test_filler.py        # 式 (9)/(10)
    ├── test_latency.py       # 式 (1)-(4)
    ├── test_cache.py         # 式 (11)
    └── test_reproducibility.py  # 种子复现
```

依赖仅标准库（测试用 `pytest`）。
