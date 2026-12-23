# Pro-Router 架构方案（据论文 · arXiv 2608.28726）

> *Pro-Router: Token-Aware Progressive Model Routing with Adaptive Edge-Cloud Collaboration for Efficient Multimodal LLM Inference*（AAAI 2027）。
> 本文档为 **A. 架构方案**，据论文（notes/2608.28726-Pro-Router.md + 原文章节/式号），不涉及实现代码。

## 1. 路由算法与路由思想

### 1.1 决策单元

**per-request / 两段渐进**。每个多模态请求先交给边缘小模型（MSLM）解码，再读其 per-token 采样分布由 verifier 打分：达标 `ship`（返回小模型答案），否则 `escalate`（上抛云端大模型 MLLM 重答）。渐进性体现在：pre-scorer 只做排序/引导，**决定权全在 token-aware verifier**（notes 存疑③）。

### 1.2 输入信号

- **verifier 输入**：边缘解码每 token 的采样分布，构造 4 个特征 `[chosen_logprob, max_prob, neg_entropy(top-20), position_frac]`——真实生成 token 的 log-prob、候选集最大概率、top-20 负熵、位置比例。
- **pre-scorer 输入**（可选）：TF-IDF + 图像数 + 长度，做 logistic 回归排序，**只排序不决定**。

### 1.3 打分 / 预测方式

- **token-aware verifier**：读每 token 4 特征 → 2 层 transformer encoder → sigmoid，输出出货置信 `p = P(小模型答案正确) ∈ [0,1]`。
- 相对请求级 scorer 的优势（notes：verifier 2–3ms vs scorer 47–119ms）在于**无需第二次模型生成**，只复用边缘解码的 log-probs，短答案约 1ms。

### 1.4 路由规则

`p ≥ τ → ship`（返回小模型答案）；`p < τ → escalate`（云端大模型重答）。阈值 `τ` **由 calibration 固定**（notes 存疑②：论文只写 "fixed by calibration"，未给逐字公式）。

### 1.5 训练信号

- **correctness 标签**：LLM judge vs gold 判正确性 → AUARC（区分正确/错误）。
- **pairwise 标签**：win/tie vs 大模型 → AUACC（区分小模型是否已达大模型水平）。
- verifier 离线训练于小模型（Qwen2.5-VL-7B）答案；τ 校准按 ship-rate / min-accuracy / max-loss 阈值拣选。

### 1.6 目标函数

论文 **Eq.1 给出标量 gain 函数 `G=ΣηL·L + ΣηS·S·s(a−λ(1−a))`**（吞吐导向的有效吞吐 req/s），**非质量-成本-延迟效用**，仍**无货币成本轴**。实际追求的是「质量回收 × 延迟/吞吐」的 trade-off：所谓 "accuracy-cost frontier" 实为 **PGR**（质量回收比例，见下），成本轴缺位（notes 存疑①）。

### 1.7 质量 / 成本 / 延迟口径（引原文）

- **质量**：AUROC（路由信号区分好坏答案的能力）+ shipping accuracy + **PGR = (acc_pipeline − acc_small) / (acc_large − acc_small)**（质量回收比例）。小模型 Qwen2.5-VL-7B 等，云端 Qwen2.5-VL-72B；15 个 benchmark（文本/单图/多图）。
- **成本**：**论文未定义货币成本（成本轴缺位）**——正文 "cost" 指计算开销/资源占用（设备容量 req/s、抢占 GPU 算力、侧模型大小）；"accuracy-cost frontier" 实为 PGR。
- **延迟**：独立轴（A），四类——路由信号时延（verifier 2–3ms vs scorer 47–119ms）、端到端 serving 时延(ms)、端到端吞吐(req/s)、网络时延鲁棒性（RTT 0/200/1000ms 吞吐保留：200ms 90–95%、1000ms 90–96%）。

> 帕累托维度 = **质量(AUROC/PGR) × 延迟 × 吞吐/资源**，**无货币成本轴**（降级为「质量-延迟-吞吐」）。拓扑：边缘-云端两层（无设备层），多模态。

## 2. 关键定义速查

| 符号 / 术语 | 定义 | 出处 |
|---|---|---|
| MSLM / MLLM | 边缘小模型（GPU）/ 云端大模型 | 标题/§Algorithm |
| pre-scorer | TF-IDF+图像数+长度 logistic 排序（只引导） | §Algorithm |
| verifier 4 特征 | `[chosen_logprob, max_prob, neg_entropy(top-20), position_frac]` | §Algorithm |
| `p` | verifier sigmoid 出货置信 = P(答案正确) | §Algorithm |
| `ship` / `escalate` | 返回小模型答案 / 上抛云端 | §Algorithm |
| `τ` | ship/escalate 阈值（calibration 固定） | §Calibration |
| PGR | `(acc_pipeline − acc_small) / (acc_large − acc_small)` | §Evaluation |
| AUROC / AUARC / AUACC | 区分好坏 / 区分正确错误 / 区分 win-tie | §Evaluation |
