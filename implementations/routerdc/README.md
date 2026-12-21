# RouterDC（arXiv:2409.19886）离线参考实现

> Query-Based Router by Dual Contrastive Learning for Assembling Large Language Models

本目录实现 RouterDC 的**纯 Python、离线可跑**参考版本：输入「观测（query 文本）+ 候选 endpoint 列表」，输出「选中的单个 endpoint（argmax，或按相似度排序）」。不依赖网络、真机、付费 API 或 GPU；训练/拟合离线、给定随机种子可复现。

## 1. 算法对应关系（论文 ↔ 代码）

论文符号与实现位置一一对应（详见 `notes/2409.19886-RouterDC.md` 与 arXiv 原文）：

| 论文 | 内容 | 实现 |
|---|---|---|
| 式 (3) | `R(x;θ) = softmax[sim(E(x;w), k_1), …, sim(E(x;w), k_T)]`，`sim` 为余弦相似度 | `routerdc/model.py::RouterDC.probabilities` |
| 式 (4) | 样本-LLM 对比损失：top-`K_+` 为正、`s_i^(t)<0.5` 中 bottom-`K_-` 为负 | `model.py::sample_llm_loss` |
| 式 (5) | 样本-样本对比损失：1 个簇内正样本 + `H` 个簇外负样本 | `model.py::sample_sample_loss` |
| 式 (6) | 总损失 `L = L_sample-LLM + λ·L_sample-sample` | `model.py::total_loss` |
| Algorithm 1 line 20 | 推理 `t' = argmax_t sim(E(x';w), k_t)` | `RouterDC.route` |

可学习参数 `θ = {w, k_1, …, k_T}`：编码器头 `W`（`p × d_in`）+ LLM embedding `K`（`T × p`），两者都用 Adam 训练，梯度为解析推导（`model.py::loss_and_gradients`），并被 `tests/test_losses.py` 的数值梯度校验。

## 2. 快速开始

```bash
cd implementations/routerdc
python -m pytest            # 19 个单测
python -m routerdc.cli       # 离线合成数据上训练 + 路由演示
```

```python
from routerdc import RouterDC, HashingFeatureExtractor, make_synthetic_data, fit

data = make_synthetic_data(n_queries=240, endpoints=("llm-a", "llm-b", "llm-c", "llm-d"), seed=0)
extractor = HashingFeatureExtractor(feature_dim=256, seed=0)
router = RouterDC(data.endpoints, extractor, embed_dim=32, seed=0)

# 离线拟合（式 4/5/6）
fit(router, data.queries, data.scores, data.cluster_ids,
    epochs=120, lr=2e-2, k_pos=1, k_neg=3, h=3, lam=1.0, seed=0)

router.route("math equation solve sum")   # -> 选中的单个 endpoint
router.rank("math equation solve sum")    # -> 按相似度降序的 endpoint 列表
router.scores("math equation solve sum")  # -> 各 endpoint 的路由概率（式 3）
```

输入是「query 文本 + 候选 endpoint 列表」，输出「单个选中 endpoint（或排序）」，与 DeviceRouterBench 的对接口径一致（成本/延迟由 bench 侧用 token/每步 seconds 补，本路由器本身不计算成本/延迟——论文主方法即质量优先的 argmax 路由）。

## 3. Fidelity 边界（务必阅读）

本实现是**离线降级版**，以下三处与论文原文不同，**均为刻意降级、非伪造**：

1. **查询编码器**：论文用 mDeBERTaV3-base（86M）编码 query。该预训练模型离线不可得，故以可注入接口 `FeatureExtractor` 抽象，默认 `HashingFeatureExtractor`（确定性 bag-of-hashing + L2 归一化 + 可学习线性头 `W`）。**它不理解语义**，只在词汇表面共现层面工作；要还原论文精度需注入真实句编码器（实现 `FeatureExtractor.encode` 即可，其余前向/损失/训练无需改动）。
2. **训练信号 `s_i^(t)`（式 1/2）**：论文用真实 LLM 对 query 采样 `M` 次或取 logprob 构造得分。离线无法调用真实 LLM，故以**合成数据**替代：按 topic 给每个 endpoint 分配种子化 skill 分布，用 `M` 次伯努利「正确/错误」抽样平均得到 `s_i^(t)`（式 1 形式）。这是**合成的质量标签**，不是真实模型性能。
3. **聚类（式 5）**：论文用 mDeBERTa + t-SNE + k-means 聚类；本实现直接在哈希特征上跑纯 numpy k-means（无 t-SNE）。

此外，论文**未定义** per-query 成本/延迟（成本仅在 Appendix I 引用 RouterBench 且量纲未给；延迟仅报告整测试集 `Time(m)` 总推理时间），故本实现**不建模成本/延迟**，只做质量信号上的 argmax 路由。

**因此：本实现的数值结果（准确率等）只用于验证算法前向/损失/可复现性的正确性，不得当作论文在真实 benchmark 上的复现结论。**

## 4. 可复现性

所有随机性（参数初始化、k-means、合成数据、mini-batch 采样、样本-样本负采样）都由 `seed` 显式控制（`np.random.default_rng`，无全局随机状态、无 `hash()` 随机化）。相同 `seed` 得到相同的 `W`/`K`、相同的路由决策与训练轨迹（见 `tests/test_reproducibility.py`）。

## 5. 目录结构

```
implementations/routerdc/
├── pyproject.toml
├── README.md
├── routerdc/
│   ├── __init__.py      # 公共 API
│   ├── encoder.py       # FeatureExtractor + HashingFeatureExtractor
│   ├── clustering.py    # 纯 numpy k-means
│   ├── model.py         # RouterDC、式(3)-(6)、解析梯度
│   ├── training.py      # Adam + fit（Algorithm 1）
│   ├── data.py          # 合成训练数据 + 真实 argmax 标签
│   └── cli.py           # 命令行演示
└── tests/
    ├── test_forward.py            # embedding→余弦→softmax→argmax
    ├── test_losses.py             # 对比损失数值 + 数值梯度校验
    ├── test_reproducibility.py    # 种子复现
    └── test_training.py           # 端到端离线训练
```

依赖仅 `numpy`（测试用 `pytest`）。
