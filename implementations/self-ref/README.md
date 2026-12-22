# Self-REF 置信 token 路由（arXiv 2410.13284）离线复现实现

本目录是论文 *Self-REF: Learning to Route LLMs with Confidence Tokens*
（[arXiv 2410.13284](https://arxiv.org/abs/2410.13284)）路由算法的**离线、纯 Python、
可测试复现**。它是 `DeviceRouterBench` 基线之一（issue #70，P1 待办第 1 顺位），
范式为 **confidence-token 路由（本地小模型 ↔ 云端大模型）+ 拒答**。

## 一、算法要点（对应论文章节）

- **置信 token**：往 LLM 里加两个带可训练 embedding 的特殊 token `<CN>`/`<UN>`，
  让模型自表达「预测是否正确」。§3.1 原文：
  > "the *confident token* `<CN>` should be generated when a model is confident
  > that its prediction is correct (i.e., `ŷ^{(i)} = y^{(i)}`), and the
  > *unconfident token* `<UN>` should be generated when a model is not confident
  > that its prediction is correct (i.e., `ŷ^{(i)} ≠ y^{(i)}`)."

- **训练三步**（Algorithm 1）：
  1. 用基座模型**自生成答案**并按正确与否标注置信 token；
  2. 在增强数据上微调，**不正确答案的梯度被 mask**（§3.2 原文：
     "Gradients from the incorrect answers in the unconfident samples are masked out"）；
  3. 推理时从 `<CN>`/`<UN>` token 概率取连续置信分。

- **连续置信分**（§3.2 原文）：
  > "`c_M(x^{(i)}, ŷ^{(i)}) = P(<CN>) / (P(<UN>) + P(<CN>))`."

- **路由/拒答**：置信分 `c` 高于阈值 → 使用本地小模型；`c` 低 → 路由到更强但更贵的
  大模型；`c` 过低 → **拒答（abstain）**。§5.1 结果原文：
  > "confidence-based routing of just 39% of queries can achieve comparable
  > performance to routing to the Llama3-70B-Instruct model alone."

## 二、与 DeviceRouterBench 的对接契约

- **输入**：观测（`query` + 本地模型自生成答案 `answer`）+ 候选 endpoint 列表
  （`local`/`cloud` 两档）+ 置信信号（由可注入 `ConfidenceProvider` 提供）。
- **输出**：三态决策 `action ∈ {local, cloud, abstain}`，即「选中 endpoint 或拒答」。
- **成本/延迟口径**：论文成本 = **「GPU hours + latency」的复合口径（明确含延迟）**
  （§6 原文："we measure cost primarily in terms of GPU hours and latency, excluding
  network transmission time"），**无 $/token、无价格、无 FLOPs/能耗/内存量化值**。
  延迟**并入成本（B）**，不构成独立帕累托轴（Table 1 另报 per-token latency/sec 作
  效率增益）。为补 bench 口径，`Endpoint` 带可选 `cost_per_token`/`seconds_per_step`
  字段，仅用于报告，不参与论文的路由决策。

## 三、核心接口与用法

```python
from self_ref import (
    SelfRefModel, route, sweep_thresholds, abstention_roc,
    make_default_candidates, make_synthetic_data, Observation,
)

# 1) 离线合成数据（种子可复现）：query 词面编码了潜在难度，
#    难度驱动「本地小模型自生成答案」是否正确。
data = make_synthetic_data(n=200, seed=0)

# 2) 微调置信 token head（Algorithm 1 第 (ii) 步，梯度对不正确答案 mask）。
model = SelfRefModel(seed=0).fit(
    [Observation(e.query, e.answer) for e in data],
    [e.is_correct for e in data],
)

# 3) 路由：ConfidenceProvider 由拟合后的模型充当（接真实信号见 §六）。
cands = make_default_candidates()
d = route(
    Observation(data[0].query, data[0].answer),
    cands, model,
    route_threshold=0.6, abstain_threshold=0.3,
)
print(d.action, d.confidence)  # 'local' / 'cloud' / 'abstain'

# 4) 阈值扫描（routing_rate = 路由到云端占比）与拒答 ROC（TPR vs. FPR）。
curve = sweep_thresholds(
    [Observation(e.query, e.answer) for e in data], cands, model, [0.1, 0.5, 0.9],
    local_correct=[e.is_correct for e in data],
    cloud_correct=[True] * len(data),
)
roc = abstention_roc(
    [Observation(e.query, e.answer) for e in data], model, [0.2, 0.5, 0.8],
    [e.is_correct for e in data],
)
```

## 四、运行与测试

无第三方依赖（仅标准库）。需要 Python ≥ 3.9 与 pytest。

```bash
cd implementations/self-ref
python -m pytest
```

## 五、复现性

所有随机性都来自显式种子：`make_synthetic_data(seed=...)` 生成同一份数据，
`SelfRefModel(seed=...)` 用同一初始化与全批量确定性梯度下降，因此**固定种子复现
同一置信分与路由决策**（单测 `test_fit_is_reproducible_with_fixed_seed`、
`test_sweep_is_reproducible` 覆盖）。

## 六、Fidelity 边界（务必读，诚实标注）

本实现是论文的**结构复现**，不是论文实验的复跑。以下为真实信号与本实现替代方案的
逐项对照，均为显式降级、不伪造：

| 论文成分 | 论文原实现 | 本实现离线替代 | 边界说明 |
|---|---|---|---|
| 置信 token 概率（§3.2） | 微调后 LM 输出 `<CN>`/`<UN>` 的真实 token 概率 | `ConfidenceProvider` 接口 + `SelfRefModel` 两 logit softmax head / `SyntheticConfidenceProvider` | 置信分公式 `c = P(<CN>)/(P(<UN>)+P(<CN>))` 按论文 **逐字实现**；但数值取自离线小模型，**不可与论文 Llama3-8B/Mistral-7B 的置信分数值直接比较**。 |
| 自生成答案（Algorithm 1 第 (i) 步） | Llama3-8B-Instruct / Mistral-7B-v0.3-Instruct 真实自生成 ŷ | `make_synthetic_data`：query 词面编码难度 → 合成「本地答案是否正确」 | 无真实 LM；`answer`/`is_correct` 为显式合成的自生成样本，仅用于验证管线与可复现性。 |
| 微调（第 (ii) 步） | 真实 LM 微调，不正确答案梯度 mask | `SelfRefModel.fit`：哈希 n-gram 特征 + 双 logit，全批量 CE，`mask_incorrect=True` 时对不正确答案 mask **answer 侧**梯度 | 复现「gradients from incorrect answers are masked out」的机制，但参数规模/表征与真实 LM 无关；此设计与下游正确率提升的关系论文也只做经验验证、无理论保证。 |
| 成本（§6） | GPU hours + latency（复合，含延迟） | 同左（如实保留口径），另附 `cost_per_token`/`seconds_per_step` 作报告字段 | 论文无 $/token、无价格；本实现不改口径、不补数值模型。 |
| 延迟 | 并入成本（B），非独立帕累托轴；network transmission time 被显式排除 | 未实现独立延迟轴 | 如实反映「延迟并入成本」；bench 端需延迟需外部补 `seconds_per_step`。 |

因此：**本实现产出的置信分、routing rate、accuracy 曲线与论文报告数值不可直接比较**，
但「`c = P(<CN>)/(P(<UN>)+P(<CN>))` → 阈值 → 本地/云端/拒答」这一路由规则、
Algorithm 1 的「自生成答案 → 置信 token 微调（梯度 mask）」管线、以及阈值扫描 /
拒答 ROC 结构，均按论文口径实现。**接真实置信信号只需实现 `ConfidenceProvider`**
（返回 `<CN>`/`<UN>` 的 token logits/logprobs），**路由与训练代码无需改动**。

## 七、目录结构

```
self-ref/
├── README.md
├── pyproject.toml
├── self_ref/
│   ├── __init__.py     # 包导出
│   ├── models.py       # Endpoint / Observation / RouteDecision / 状态常量
│   ├── features.py     # FeatureExtractor 接口 + 哈希 n-gram 特征
│   ├── confidence.py   # ConfidenceProvider 接口 + 置信分公式 + 合成降级
│   ├── synthetic.py    # 合成自生成样本 + 默认候选 endpoint
│   ├── train.py        # SelfRefModel：置信 token 微调（梯度 mask）
│   ├── router.py       # route / route_local_or_cloud / route_batch
│   └── routing.py      # sweep_thresholds（routing rate）/ abstention_roc
└── tests/              # pytest 单测（置信分公式 / 微调 / 三态路由 / 扫描与 ROC）
```