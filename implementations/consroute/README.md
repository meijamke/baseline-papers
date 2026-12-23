# ConsRoute（arXiv 2603.21237）· 离线纯 Python 参考实现

> Consistency-Aware Adaptive Query Routing for Cloud-Edge-Device LLMs
> （Haoyu Qiao 等，哈尔滨工业大学(深圳)，2026-03-22 预印本）
> 论文：<https://arxiv.org/abs/2603.21237>；精读笔记：`/notes/2603.21237-ConsRoute.md`；选型理由：`/SELECTION.md` §二。

本目录是**论文复现**（无官方代码）。纯 Python 标准库实现，离线可跑、不依赖
网络 / 真机 / 付费 API / GPU。

---

## 1. 算法（与论文对齐）

- **决策单元**：per-query，在端（DLM 设备）/ 边（ELM）/ 云（CLM）三层中选一个 tier。
- **输入信号**：query + 固定指令 + `[EOS]` 喂 DLM prefill，取 `[EOS]` 隐状态 `h_T`
  作查询表示（复用 prefill，无额外 encoder，KV 可复用）。
- **一致性预测**：轻量 MLP `f_θ` 预测「DLM 与更高层响应」的语义一致性 `Ŝ(x) ∈ [0,1]`。
- **阈值**：K-means 聚类（elbow 定 K），每簇用贝叶斯优化学 `(τ1, τ2)`，最大化
  `U = λ1·Acc − λ2·Latency − λ3·Cost`。
- **路由**：交给「预期与更强模型语义一致的最便宜 tier」。

### 口径（逐字，来自论文）

| 轴 | 论文英文原文 | 本实现 |
|---|---|---|
| 质量 | `Acc(π) = "average correctness of responses over all served queries"`（有参考答案 exact match，否则 LLM judge） | 每样本每 tier 的 `correctness ∈ [0,1]` |
| 成本 | `"total number of activated model parameters multiplied by the number of generated tokens"`（激活参数×生成 token，MoE 用激活 37B；**无货币成本**） | `activated_params × n_tokens`，与论文一致，**非 $** |
| 延迟 | `"expected end-to-end latency, which includes both computation time and communication delays"` | `base + per_token × n_tokens`（ms） |

> 归入「质量-成本-延迟 3D · 端边云三层」；成本=算力口径（激活参数×token），
> 延迟=独立轴（A）。见 `/成本延迟口径辨析.md`。

---

## 2. 目录结构

```
consroute/                    # 本包（纯 Python 标准库）
  __init__.py
  types.py                    # Endpoint / Observation / TrainingSample / RouteDecision ...
  encoder.py                  # 查询表示：HiddenStateRepresenter（忠实路径）+ HashFeatureRepresenter（离线回退）
  predictor.py                # f_θ：单隐层 sigmoid MLP（S_hat(x)）
  cluster.py                  # K-means（Lloyd）+ elbow 定 K
  objective.py                # U = λ1·Acc − λ2·Latency − λ3·Cost（延迟/成本按 device=0、cloud=1 归一化）
  simulator.py                # 合成数据生成（可复现、仅用于离线拟合/测试）
  thresholds.py               # 阈值优化：网格搜索 + 贝叶斯优化（RBF GP + EI）
  router.py                   # ConsRouteRouter：fit 离线，route per-query
tests/                        # pytest 单测
```

---

## 3. 运行

```bash
cd implementations/consroute
python -m pytest -q          # 全部单测（无第三方依赖，仅需 pytest）
```

最小示例（「观测 + 候选 endpoint 列表」→「选中的 endpoint」）：

```python
from consroute.simulator import default_endpoints, generate_samples
from consroute.router import ConsRouteRouter
from consroute.types import Observation

endpoints = default_endpoints()                    # device / edge / cloud 三个候选 endpoint
samples = generate_samples(endpoints, n=400, dim=8, seed=7)   # 离线合成拟合数据
router = ConsRouteRouter(endpoints, n_clusters=3, seed=7).fit(samples)

dec = router.route(Observation(query="…", representation=samples[0].representation))
print(dec.tier, dec.endpoint.name, dec.consistency, dec.thresholds)
```

复现约定：固定 `seed` → 复现同一 `(τ1, τ2)` 与 tier 选择（见 `tests/test_reproducibility.py`）。

---

## 4. Fidelity 边界（诚实标注，不伪造）

| 论文原设计 | 离线环境拿不到 | 本实现的降级处理 |
|---|---|---|
| DLM prefill 的 `[EOS]` 隐状态 `h_T` | 无真机/GPU | ① `HiddenStateRepresenter` 读 `Observation.representation` 提供 `h_T`（**可注入接口**，真机接上 DLM prefill 即用）；② `HashFeatureRepresenter` 用 query 词元的确定性哈希向量作**离线回退**——它**不是**隐状态，仅保证「无模型也能跑」 |
| Qwen3-Reranker-4B 相似度 / DeepSeek-V3 judge 作一致性标签 | 无重排器/judge/付费 API | 监督标签经 `TrainingSample.consistency` **注入**（离线用 `simulator.generate_samples` 的合成标签） |
| 轻量 MLP `f_θ`（"only 5M parameters"，§V-C1） | 无 5M 参数规模的训练/运行条件 | `MLPConsistencyPredictor(hidden_dim=16)`（`router.py:81`，≈百级参数）单隐层**离线替身**——结构复现，非 5M 规模（实现降级声明） |
| 贝叶斯优化（在线增量 BO 更新） | 在线环境真实反事实反馈不可得（仅观测被服务 tier） | 离线 `fit` 每簇跑一次确定性 BO（RBF GP + EI）；在线增量**已实现** `refresh_thresholds(new_samples, window=None)`（论文式(10)/Algorithm 2），对相关簇在滑窗重跑 BO；**fidelity：需窗口各 tier 的 outcomes 注入**（`TrainingSample`），未伪装完整在线闭环 |
| 成本轴换算成 $ | 论文本就用计算量口径 | 保持 `激活参数 × token`（非 $），换算到货币需外部 bench 提供价格，未做 |

**明确不做的**：不对 hidden state / logprob / GPU 观测做任何伪造——拿不到就用上面的注入接口
+ 合成数据，并在接口类型与文档中显式区分「忠实路径」与「回退路径」。

---

## 5. 由本实现显式规定并声明的设计选择（第 1 条为 τ1/τ2 符号约定对调）

论文 Algorithm 1 Lines 6–11 已给逐字三分支（τ1>τ2）；除第 1 条符号约定对调外，其余论文未逐字给出，以下为本实现的选择：

1. **τ1/τ2 符号约定与论文对调**：论文用 τ1 作 device（DLM）门限、τ2 作 cloud（CLM）门限（τ1>τ2，分支 `Ŝ>τ1→DLM / Ŝ>τ2→ELM / else→CLM`）；本实现把 device 门限命名为 `tau2`、cloud 门限命名为 `tau1`（要求 `tau1 ≤ tau2`），即 `Ŝ ≥ τ2 → device`（最便宜），`τ1 ≤ Ŝ < τ2 → edge`，
   `Ŝ < τ1 → cloud`（最强）。路由语义（高一致性→最便宜 tier）与论文一致，仅符号命名对调、边界由论文严格 `>` 改为 `>=`。
2. **λ1/λ2/λ3**：论文未给数值；默认 `(1.0, 0.2, 0.2)`（`objective.DEFAULT_LAMBDAS`），可注入调参。
3. **归一化**：延迟与成本分别线性映射到 device=0、cloud=1（对应论文
   `device=(0,0)、cloud=(100,100)`），参考 token 数取拟合集均值。
4. **elbow 定 K**：用 Kneedle 风格「到首尾连线距离最大」判肘（论文只说「elbow 定 K」）。
5. **BO 实现**：RBF-GP + Expected Improvement 在 `(τ1,τ2)` 合法三角网格上优化，确定性。

---

## 6. 单测覆盖

按工单验收标准：一致性子分（`test_consistency.py`）、阈值分支（`test_thresholds.py`）、
tier 选择（`test_router.py`）、种子复现（`test_reproducibility.py`）。