# Self-REF 架构方案（据论文 · arXiv 2410.13284）

> *Self-REF: Learning to Route LLMs with Confidence Tokens*（cs.CL arXiv 预印本，v3 2025-06-19）。
> 本文档为 **A. 架构方案**，据论文（notes/2410.13284-Self-REF.md + arXiv 原文章节），不涉及实现代码。

## 1. 路由算法与路由思想

### 1.1 决策单元

**per-query（每查询 + 其自生成答案）**。每个查询由本地可微调的小模型先自生成答案 `ŷ`，再据该答案的置信分在「本地小模型 / 云端大模型」间路由，或直接**拒答（abstain）**。§3.1 对「local」的边界定义：

> "a model that one has the ability to fine-tune (as opposed to API access)"

### 1.2 输入信号

- 路由输入：查询 `x` + 本地小模型**自生成的答案 `ŷ`**。置信 token 标注的对象是 `ŷ` 本身（基座模型先作答，再对该答案判正确与否），而非 ground-truth 答案（§3.1/Algorithm 1）。
- 置信信号：微调后 LLM 对两个带可训练 embedding 的特殊 token `<CN>`（confident）/`<UN>`（unconfident）的输出概率（logits / log-probabilities）。

### 1.3 打分 / 预测方式

从 `<CN>`/`<UN>` token 概率归一化取**连续置信分**（§3.2，无式子编号）：

> "After training, one can extract a continuous confidence score `c_M(x^{(i)}, ŷ^{(i)}) ∈ [0,1]` … `c_M(x^{(i)}, ŷ^{(i)}) = P(<CN>) / (P(<UN>) + P(<CN>))`."

语义：`c` 越大表示模型对「`ŷ` 正确」越自信。两个 token 的语义（§3.1，无式子编号）：

> "the *confident token* `<CN>` should be generated when a model is confident that its prediction is correct (i.e., `ŷ^{(i)} = y^{(i)}`), and the *unconfident token* `<UN>` should be generated when a model is not confident that its prediction is correct (i.e., `ŷ^{(i)} ≠ y^{(i)}`)."

### 1.4 路由规则

- 低置信（`c` 低于路由阈值 `t`）→ 路由到更强但更贵的云端大模型（§5.1）。
- 置信过低（低于拒答阈值）→ **拒答（abstain）**，不服务（§4.2 / Figure 3 的 ROC）。
- 三态决策 `{local, cloud, abstain}`，由两个置信阈值主导；论文用多个路由阈值 `t` 刻画「accuracy vs routing rate」权衡（Figure 2），Figure 3 单独刻画拒答 ROC（TPR/recall vs FPR）。

### 1.5 训练信号（Algorithm 1 三步）

1. **自生成 + 标注**：用基座模型自生成答案 `ŷ^{(i)}`，按 `ŷ^{(i)} = y^{(i)}` 与否标注置信 token（`<CN>` 或 `<UN>`）。
2. **微调（梯度 mask）**：在增强数据上微调，**不正确答案（unconfident 样本）的梯度被 mask**（§3.2 原文："Gradients from the incorrect answers in the unconfident samples are masked out"）。
3. **推理**：从 `<CN>`/`<UN>` 概率取连续置信分（§1.3 公式）。

### 1.6 目标函数

论文无显式统一目标函数式：

- 置信分学习目标 = 让 `<CN>`/`<UN>` 对齐「预测正确 / 错误」（§3.1）。
- 路由目标 = 在与 Llama3-70B-Instruct **质量持平（comparable performance / parity）**下最小化路由比例（§5.1）。
- §3.3 的 "How does one trade-off between cost and accuracy?" 为文字目标、无形式化。

### 1.7 质量 / 成本 / 延迟口径（引原文）

- **质量**：accuracy（预测正确 `ŷ=y`；Table 1/2 的 "Acc."），目标是与 Llama3-70B-Instruct 持平（§5.1 "comparable performance"）。**全文无 accuracy 显式公式、无 "Acc."/"Route" 定义式**（note 已标存疑）。
- **成本**：**复合（含延迟成分）**——§6 原文："we measure cost primarily in terms of GPU hours and latency, excluding network transmission time between models …"。**无 $/token、无价格、无 FLOPs/能耗/内存量化值**；monetary cost 仅定性提及（"lower monetary cost"、"limited budget for API calls"）。
- **延迟**：**并入成本（B）**。latency 被并入 cost（§6），又单独报告 per-token latency (sec) 与 speed-up（Table 1）作效率增益，但**不构成独立第三帕累托轴**（Figure 2 横轴 routing rate、纵轴 accuracy，非 latency）；"network transmission time"（跨机传输时间）被显式排除，故真实端到端延迟未被刻画。

> 帕累托维度 = **质量(accuracy) × 成本(GPU hours + latency，延迟并入) 2D**；无独立延迟轴。因 latency 被显式量化（Table 1），可退化为「质量-延迟」端端 2D。拒答侧是另一条纯质量前沿（ROC：TPR/recall vs FPR，无成本轴，Figure 3）。

## 2. 关键定义速查

| 符号 / 概念 | 定义 | 出处 |
|---|---|---|
| `<CN>` / `<UN>` | 置信 / 非置信特殊 token（带可训练 embedding） | §3.1 |
| `ŷ` | 本地模型自生成答案 | §3.1 / Algorithm 1 |
| `c_M(x, ŷ)` | 连续置信分 `P(<CN>)/(P(<UN>)+P(<CN>))` | §3.2 |
| 路由阈值 `t` | 低置信路由到云的阈值 | §4.2 / Figure 2 |
| 拒答（abstain） | 置信过低拒绝服务 | §4.2 / Figure 3 |
| routing rate | 路由到云的比例（Figure 2 横轴） | Figure 2 / Table 2 |
| 成本 | GPU hours + latency（含延迟，排除网络传输） | §6 |
