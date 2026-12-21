# BABR — Boundary-Adaptive Bellman Routing（arXiv 2612.02027）参考实现

> 多阶段级联（fixed chain / skip-connected DAG）LLM 路由：per-step 输出 `commit / continue / defer-human`，在 **selective-risk ≤ α** 与 **automation-coverage ≥ κ** 联合约束下最小化**轨迹成本**，并提供**有限样本部署证书**。纯 Python（仅 `numpy`）、离线可跑、不依赖网络/真机/付费 API；自带 pytest 单测。

## 算法结构（与官方实现/notes 式子对应）

| 组件 | 作用 | 本文实现 |
|---|---|---|
| 轨迹成本 | 累积模型调用成本 ``c_v`` + 人工 deferral 成本 ``h``，单位 A10 等值 GPU-seconds；云端 `$` 按 `r_A10=$0.203/A10 GPU-hour` 换算，`h = m·c_GPT`（`m∈{0.1,…,10}`） | `cost.py` / `Endpoint.cost` |
| 拓扑 | fixed chain / skip-connected DAG 的路径状态（path-state）枚举 | `topology.py` |
| 风险预测 | 每路径状态校准后的 commit-risk 预测器 `p_s = P(该模型错 | 合法路径特征)`：L2 logistic + isotonic 校准 | `models.py::CalLogit` / `risk.py` |
| continuation-aware dual Bellman | `V_s = min(Q_commit, Q_defer, min_j [c_j + g_{s→j}(F_s)])`，`Q_commit = μ(p_s−α)−ν`、`Q_defer = h`；`g_{s→j}` 是只用当前路径特征拟合下游价值的 ridge 回归（continuation value 不含下游信号） | `bellman.py::train_dp` |
| 模拟器 | 前向重放策略，逐行输出 commit/continue/defer 路径、轨迹成本、错判/覆盖计数 | `bellman.py::simulate` |
| 有限样本证书 | 精确单侧 **Clopper–Pearson** 区间：risk upper ``U=Beta_{1−δr}(K+1,M−K)``、coverage lower ``L=Beta_{δc}(M,n−M+1)``（incomplete beta 纯 numpy 实现） | `certify.py` |
| 证书感知准入规则 | 默认 `widthcap:2.0:0.2`：`U + min(λ·w_r, ρ·α) ≤ α` 且 `L ≥ κ` | `rules.py` |
| 两阶段边界搜索 | Phase 1（generate）在 `D_fit` 留出折上对偶变量（μ_bar, ν_bar）做边界扫描并**冻结**候选对偶类；Phase 2（select）在 `D_opt` 上按动作向量去重、选最小成本可准入策略、在 `D_cert` 上一次性出证书 | `dual.py` |

每步 `select`/`route` 返回完整 `commit/continue/defer` 轨迹与最终选定端点（或 `human` deferral），即「选中的端点（或排序）」的 step 级形式。

## 安装与测试

依赖仅 `numpy`（离线）。在 `implementations/babr/` 下：

```bash
python -m pytest
```

覆盖：`commit/continue/defer` 三分支、Bellman 价值递归、automation-coverage / selective-risk 约束证书、Clopper–Pearson 数值、准入规则代数、calibrated risk predictor、**固定种子复现同一轨迹决策**。

## 用法

```python
from babr import BABRRouter, make_calibration, make_queries

router = BABRRouter(alpha=0.15, kappa=0.5, h_ratio=1.0, seed=0)
router.fit(make_calibration(1000, seed=11))          # 离线拟合（合成校准集）

for d in router.route_many(make_queries(8, seed=5)):  # per-step 决策
    print(d.path, "->", d.selected_endpoint, round(d.trajectory_cost, 2))

print(router.result_["cert_pass"], router.result_["cert_U"], router.result_["cert_L"])
```

更细粒度接口：`select` 语义由 `route(query)`/`route_many(queries)`/`evaluate(rows)` 提供。真实/评测环境把 `make_calibration` 换成从 DeviceRouterBench 读取的「缓存模型输出 + 正确性标签」即可（见下方 fidelity 边界第 4 条）；`route` 输出直接喂给 bench 的端点调度层。

## Fidelity 边界（诚实标注，不得伪造）

1. **本文是论文复现，不是官方代码直接接入**。官方仓库 `XLIAaron/BABR` 本 worker 已实际下载并逐文件对照（`dual_guided_core.py` 的两阶段边界搜索、`TOPO_REGISTRY` 成本台账、`backends/topo_dp.py` 的 Bellman DP 与模拟器、`certify.py` 的 Clopper–Pearson、`rules.py` 的 widthcap 规则、`topo_features.py` 的特征合法性），但官方实现依赖 `pandas/scipy/scikit-learn/pyarrow` 且需 `canonical_{mmlu,hotpotqa}.parquet`（未随仓库发布）与 GPU/API 预处理，本环境无法原样运行；故将其**路由算法核心**在纯 `numpy` 下重写，等价语义（L2 logistic + isotonic 校准、`StandardScaler+Ridge` 的 continuation 回归、CP 区间、widthcap 准入）而非 sklearn/scipy 内部实现的逐行拷贝。结构严格按 `notes/2612.02027-BABR.md` 与 `SELECTION.md` 复现。
2. **回归器超参与官方有一处简化**：官方向后端用交叉验证在 `C∈{0.01,0.1,1,10}` 里选 logistic 的 `C`，本实现为确定性固定 `C=1.0`（避免 CV 引入种子敏感性）；ridge 固定 `alpha=1.0`，与官方一致。若需要，可回填 CV 逻辑。
3. **延迟**：论文全文 latency 零命中、完全缺失（`notes` 已判明），故本实现**不建模延迟**，也不臆造延迟轴；轨迹成本不含任何时间/延迟成分。
4. **输入信号无降级**：BABR 所需输入为「每端点缓存模型输出的置信家族特征（conf/uncertainty/entropy/margin）+ 查询静态特征 + 两两一致性 + 正确性标签」，均为可在离线缓存的模型输出上计算的信号，**不涉及 hidden states / logprob / GPU 实时推理**；故无需降级伪造，但本实现仍提供「可注入接口（`Query.features`/`Query.labels`）+ 合成测试数据」用于离线单测与演示。
5. **合成数据仅用于测试/演示**：`synthetic.py` 生成的是「难度驱动、置信度带噪」的说明性校准集，代表不了任何真实 MMLU/HotpotQA 分布，不得当作论文评测结果；真实校准应替换为 DeviceRouterBench 的缓存输出与标签。
6. **证书口径**：Clopper–Pearson 为精确单侧二项区间，本实现纯 numpy 重写，已与 `scipy.stats.beta.ppf` 对拍至 ~1e-15。`(δr, δc)` 在 `D_opt` 上调优 (δr+δc=δ=0.10)。默认分流比例为 30/30/30/10（fit/opt/cert/test），与官方固定 3000/3000/6000 的「余量进 test」策略不同（为让离线小样本可跑）；分流转为 fractions 不影响两阶段算法本身。

## 复现性

`fit` 内的分割（`make_split`）、`subsplit_fit`、以及各回归器（Newton logistic、PAV isotonic、闭式 ridge）都是确定性的；随机仅来自注入的合成数据种子。同一 `seed` + 同一校准集 → 同一分割、同一风险预测器、同一策略 → 同一 `commit/continue/defer` 轨迹（见 `tests/test_router.py::test_seed_reproduces_trajectories`）。