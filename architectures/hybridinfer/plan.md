# HybridInfer 架构方案（据论文 · arXiv 2609.30270）

> *HybridInfer: Thermal-Aware RL Tier Routing for On-Device/Edge/Cloud LLM Inference*（cs.LG，单作者独立预印本，8 页）。
> 本文档为 **A. 架构方案**，据论文（notes/2609.30270-HybridInfer.md + 原文章节/式号），不涉及实现代码。
> 注意：这是**端边云三层热感知路由**（离线表格 Q-learning），三维质量-成本-延迟齐全，另多一条正交「热裕量/热惩罚」维度；论文声称代码 `SimranKoul2026/HybridInfer` 但**实测 404**。

## 1. 路由算法与路由思想

### 1.1 决策单元

**per-query（每次推理请求）**。每个查询按（热裕量 × 复杂度）状态选一个 tier：设备 Llama 3.2 3B q4（MLC-LLM）、边缘 Llama 3.1 8B + dense 检索（Ollama）、云端 GPT-4o。

### 1.2 输入信号

- **状态 =（热裕量 5 档 × 复杂度 3 箱）= 15**；复杂度 = `word_count + 20·multiStepFlag`，两阈值 **30 / 70**（<30 简单、[30,70) 中等、≥70 复杂）。
- **四路信号进奖励**：质量 q（BERTScore-F1）、延迟 ℓ（总延迟 ms + TTFT）、成本 c（USD/query）、热惩罚 p。
- **动作 = 3 tier**（on-device / edge / cloud）。

### 1.3 打分 / 预测方式

**离线表格 Q-learning**：128 条转移离线训练出 15×3 Q 表；推理时 `观测 → 状态 → argmax Q → tier`。无神经网络、无在线探索。

### 1.4 路由规则

`argmax_a Q(s,a)` 贪心选 tier（tie 取最小下标）。核心洞见（论文主论点）：**无 `b_local` 时最优策略退化为全 offload**——locality bonus 是热感知路由有意义的**必要条件**；有 `b_local` 时，同复杂度下热裕量越高越敢 on-device、复杂度越高越往 cloud。

### 1.5 训练信号 / 目标函数

奖励（逐字）：`r = w_q·q − w_l·ℓ − w_c·c − w_t·p + b_local·1[a=on-device]`。离线批量 Q 更新 `Q[s][a] += α(r + γ·max_a' Q[s'][a'] − Q[s][a])`。权重 `w_q/w_l/w_c/w_t/b_local` 与奖励项 c 的归一化公式论文**未逐字给出**。

### 1.6 失败模式与降级

- **样本极小**：128 训练转移、60 test prompt、C7 n=87、单设备×3 复现——结论统计力弱。
- **on-device 崩溃结论绑定工具链**：绑定 MLC-LLM + Adreno；换工具链结论可能不成立。
- **单作者独立预印本**、无同行评审；元数据日期与编号矛盾。
- **代码 404**：无法核对原实现。

### 1.7 质量 / 成本 / 延迟口径（引原文）

- **质量**：冻结 gold 参考答案（Claude Opus 4.8 生成，210 条）评分，主指标 **BERTScore-F1 (roberta-large)**、次指标 ROUGE-L（**语义相似度而非准确率**）。
- **成本**：每查询货币成本 **USD/query**（cloud GPT-4o 0.0053±0.0005；on-device/edge 0.0000；C7 路由 0.0017）；奖励项 c 归一化（归一化公式未逐字给出）。＝ **纯货币（USD/query）**，**不含延迟成分**。
- **延迟**：每查询总延迟(ms) + TTFT（cloud 6303ms、edge 17991ms、on-device 28522ms、C7 19124ms；吞吐 token/s）。＝ **(A) 独立轴**，进奖励 `w_l·ℓ` 项。

> 帕累托维度 = **质量(BERTScore-F1) × 延迟(ms) × 成本(USD/query) 三维齐全**，另多一条正交「热裕量/热惩罚」维度。端边云三层，与 edge-router 完全对齐；去掉成本轴可退化出端端 2D（质量-延迟）。

## 2. 关键定义速查

| 符号/组件 | 定义 | 出处 |
|---|---|---|
| 状态 | 热裕量 5 档 × 复杂度 3 箱 = 15 | 论文状态空间定义 |
| 复杂度 | `word_count + 20·multiStepFlag`，阈值 30/70 | 论文状态空间定义 |
| 动作 | 3 tier：on-device / edge / cloud | 论文动作定义 |
| q / ℓ / c / p | 质量(BERTScore-F1) / 延迟(ms) / 成本(USD) / 热惩罚 | 奖励式 |
| b_local | locality bonus，仅 on-device 动作获得 | 奖励式 |
| Q-learning | 离线表格，15×3 Q 表，128 转移 | 论文训练定义 |
| 热裕量 headroom | 5 档（4=最充裕/最凉，0=无裕量/最热） | 状态空间 |
| 全 offload 退化 | 无 b_local 时最优策略全 offload | 论文核心洞见 |