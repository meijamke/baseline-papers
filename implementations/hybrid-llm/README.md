# Hybrid-LLM 查询路由（arXiv 2404.14618）离线复现实现

本目录是论文 *Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing*
（[arXiv 2404.14618](https://arxiv.org/abs/2404.14618)）的路由算法的**离线、纯 Python、
可测试复现**。它是 `DeviceRouterBench` 基线之一（issue #44；SELECTION.md P0 #3），
范式为 **cascade/阈值（edge-cloud 查询难度路由）**。

## 一、算法要点（对应论文章节）

- **决策单元**：per-query（每次请求 → 小模型 / 大模型二选一）。
- **输入信号**：query 文本。论文用 DeBERTa-v3-large 编码器预测 router 分数
  （§3、§4.1）。
- **Router Score**：目标是估计 `Pr[H(x) ≥ 0]`，其中 `H(x) = q(S(x)) − q(L(x))`
  是小模型响应质量减大模型响应质量（§3 "Quality Gap"）。
- **路由规则**：router 分数**高于阈值 τ** 的「easy」查询路由到小模型，其余到大模型；
  τ 可按用户所需质量动态调节（§4.5）。
- **三种训练标签**（§3，式(1)–(4)）：
  1. 确定式（Eq.1）：`y_i^det = 𝟙[q(S(x_i)) ≥ q(L(x_i))]`，二元交叉熵。
  2. 概率式（Eq.2）：`y_i^prob = E[𝟙[q(S(x_i)) ≥ q(L(x_i))]]`（多采样均值软标签）。
  3. 数据变换（Eq.3/4）：`y_i^trans(t) = Pr[q(S(x_i)) > q(L(x_i)) − t]`，
     `t* = argmax_t (1/N²) Σ |y_i^trans(t) − y_j^trans(t)|`（网格搜索），再用 `y_i^trans(t*)` 训练。

## 二、与 DeviceRouterBench 的对接契约

- **输入**：观测（query 文本） + 候选 endpoint 列表（`small`/`large` 两档）。
- **输出**：阈值比较后选中的 endpoint。
- **成本/延迟口径**：论文成本 =「路由到小模型的占比」这一**无量纲代理**（§2.3），
  延迟**缺失**（未作为路由轴；§4.4 仅测 router 开销证明可忽略）。为补两端点口径，
  `Endpoint` 上带可选的 `cost_per_token` 与 `seconds_per_step` 字段，仅用于报告，
  不参与论文的路由决策。

## 三、核心接口

```python
from hybrid_llm import (
    LogisticRouter, SyntheticQualityScorer,
    route, sweep_thresholds,
    make_default_candidates, make_synthetic_data,
    deterministic_labels,
)

# 1) 离线合成数据（种子可复现）：query 文本编码了潜在“难度”，
#    难度驱动小/大模型的响应质量差。
data = make_synthetic_data(n=200, seed=0)

# 2) 训练标签（式(1)）：注入式质量打分器替代 BART score。
scorer = SyntheticQualityScorer()
labels = deterministic_labels(
    [scorer.quality(e.small_response, e.reference) for e in data],
    [scorer.quality(e.large_response, e.reference) for e in data],
)

# 3) 训练 router（注入式特征提取器替代 DeBERTa；全批量 BCE 梯度下降）。
router = LogisticRouter(seed=0).fit([e.query for e in data], labels)

# 4) 路由：输入观测 + 候选 endpoint，输出选中 endpoint。
candidates = make_default_candidates()
decision = route(data[0].query, candidates, router, threshold=0.5)
print(decision.endpoint.name)  # 'small' 或 'large'

# 5) 阈值 τ 扫描：得到 cost advantage（路由到小模型占比）曲线。
curve = sweep_thresholds(
    [e.query for e in data], candidates, router,
    thresholds=[0.1, 0.3, 0.5, 0.7, 0.9],
)
```

## 四、运行与测试

无第三方依赖（仅标准库）。需要 Python ≥ 3.9 与 pytest。

```bash
cd implementations/hybrid-llm
python -m pytest
```

## 五、复现性

所有随机性都来自显式种子：`make_synthetic_data(seed=...)` 生成同一份数据，
`LogisticRouter(seed=...)` 用同一初始化与全批量确定性更新，因此**固定种子复现同一
路由决策**（单测 `test_fit_is_reproducible_with_fixed_seed` 覆盖）。

## 六、Fidelity 边界（务必读，诚实标注）

本实现是论文的**结构复现**，不是论文实验的复跑。以下为真实信号与本实现替代方案的
逐项对照，均为显式降级、不伪造：

| 论文成分 | 论文原实现 | 本实现离线替代 | 边界说明 |
|---|---|---|---|
| Router 编码器（§4.1） | DeBERTa-v3-large（300M） | `FeatureExtractor` 接口 + `HashingNgramFeatures`（字符 n-gram 哈希嵌入） | 线性 logistic 头 + 哈希词法特征，仅能捕获 query 字面与难度相关性；无真实语义表征。 |
| 质量指标（§2.3） | BART score（`q(z)`） | `QualityScorer` 接口 + `SyntheticQualityScorer`（字符 n-gram/token 重叠的词法代理） | 与 ground-truth 的词法重合单调相关，但**不是**神经质量指标，数值不可与论文 BART score 直接比较。 |
| 训练数据 | MixInstruct 真实查询/响应 | `make_synthetic_data` 生成的合成语料 | query 难度由词表硬/易词人为注入；仅用于验证管线与可复现性。 |
| 成本（§2.3） | cost advantage = 路由到小模型占比（无量纲代理） | 同左（如实保留该口径） | 论文本身未锚定货币/FLOPs/能耗；本实现不改口径，另附 `cost_per_token`/`seconds_per_step` 作 bench 报告字段。 |
| 延迟 | 论文未定义路由延迟轴（§4.4 仅证 router 开销可忽略） | 未实现延迟轴 | 如实反映论文「延迟缺失」；bench 端如需延迟需外部补 `seconds_per_step`。 |

因此：**本实现产出的 router 分数、cost advantage 曲线与论文报告的数值不可直接比较**，
但「query → router 分数 → 阈值 → 选小/大模型」这一路由规则、三种标签（式(1)–(4)）
的训练管线、以及阈值 τ 扫描曲线结构，均按论文口径实现。将真实 DeBERTa 编码器 /
BART score 接入只需实现 `FeatureExtractor` / `QualityScorer` 两个接口，路由与训练
代码无需改动。

## 七、目录结构

```
hybrid-llm/
├── README.md
├── pyproject.toml
├── hybrid_llm/
│   ├── __init__.py
│   ├── models.py      # Endpoint / Observation / RouteDecision
│   ├── features.py    # FeatureExtractor 接口 + 哈希 n-gram 特征
│   ├── labels.py      # 式(1)–(4) 三种标签 + t* 网格搜索
│   ├── quality.py     # QualityScorer 接口 + 词法代理打分
│   ├── router.py      # Router 接口 + LogisticRouter（离线拟合）
│   ├── routing.py     # route / sweep_thresholds
│   └── synthetic.py   # 合成数据 + 默认候选 endpoint
└── tests/             # pytest 单测（标签 / router 前向 / 阈值分支 / τ 扫描）
```
