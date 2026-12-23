# Self-REF 实现审视（REVIEW）— 实现是否符合架构方案

> 据 `plan.md`（论文）/`views.md`（架构方案）逐项对照 `implementations/self-ref/` 代码。
> 结论 = 符合 / 部分符合 / 不符合；每条给证据（`文件:行号/函数`）+ 建议。本轮只列 gap、不改代码。
> 测试实测（2026-12-23）：self-ref **21 passed**。

## 结论

**部分符合。** 核心路由规则（`c = P(<CN>)/(P(<UN>)+P(<CN>))` → 阈值 → local/cloud/abstain）与 Algorithm 1「自生成答案 → 置信 token 微调（错误答案梯度 mask）」管线均按论文逐字/逐机制实现；输入信号与模态模型用可注入接口 + 合成数据显式降级（README 第六节已诚实标注），**无伪造**。

## 符合项（据论文一致）

| 论文成分 | 证据 | 判定 |
|---|---|---|
| 连续置信分 `c = P(<CN>)/(P(<UN>)+P(<CN>))`（§3.2） | `confidence.py:49 confidence_score`（log-space softmax 比值） | ✅ 一致 |
| `<CN>`/`<UN>` token 语义（§3.1） | `confidence.py:21-22` `CN_TOKEN/UN_TOKEN` | ✅ 一致 |
| Algorithm 1 步(i)：自生成答案 ŷ + 按正确性标注 | `synthetic.py:80 make_synthetic_data`（合成 `answer`/`is_correct`） | ✅ 一致（合成降级） |
| 步(ii)：微调 + 不正确答案梯度 mask（§3.2） | `train.py:132-137`（`mask_incorrect` 时 mask answer 侧参数梯度） | ✅ 一致（机制复现） |
| 低置信路由到更大的云模型（§5.1） | `router.py:78-81`（`c < route_threshold → cloud`） | ✅ 一致 |
| 置信过低拒答 abstain（§4.2 / Figure 3） | `router.py:82-83`、`routing.py:90 abstention_roc`（TPR/FPR） | ✅ 一致 |
| routing rate = 路由到云的比例（Figure 2 横轴） | `routing.py:60-71`（`n_cloud/n`） | ✅ 一致 |
| 报告字段不计入决策（成本/延迟口径） | `models.py:25-35`（`cost_per_token`/`seconds_per_step` 仅报告） | ✅ 一致 |

## 降级项（fidelity 边界，README 第六节已标注）

| 论文 | 实现替代 | 证据 |
|---|---|---|
| 真实 LM 输出 `<CN>`/`<UN>` token 概率 | `ConfidenceProvider` 接口 + `SelfRefModel` 双 logit head / `SyntheticConfidenceProvider` | `confidence.py:38` / `train.py:25` / `confidence.py:60` |
| 真实自生成答案 ŷ（Llama3-8B / Mistral-7B） | `make_synthetic_data` 合成（query 词面编码难度、云恒正确） | `synthetic.py:80`、`synthetic.py:112` |
| 真实 LM 微调 | `SelfRefModel.fit` 哈希 n-gram 特征 + 双 logit 全批量 CE | `train.py:79`、`features.py:25` |
| 成本 = GPU hours + latency（§6） | 如实保留复合口径，无价格模型，另附报告字段 | `models.py:34-35`、README 第六节 |

## gap / 偏差 / 风险

1. **「路由 + 拒答」的次序论文未逐字定义**：论文 §5.1 路由（accuracy vs routing rate）与 §4.2/Figure 3 拒答（TPR vs FPR）是两套独立曲线，未给出同一置信分上「先路由还是先拒答」的统一分支。实现用固定次序 `c>=route_threshold→local`、`c>=abstain_threshold→cloud`、否则 abstain，并要求 `0<=abstain_threshold<=route_threshold<=1`（`router.py:73-83`）。→ 属语义一致的合理选择且已声明，但非论文逐字复现，需标注。
2. **合成语料「云恒正确」**：`make_synthetic_data` 里 `cloud_answer` 恒为正确（`synthetic.py:112`），故 `sweep_thresholds` 的「路由到云不降准确率」单调性（`test_sweep.py:29-42`）在真实云模型非恒正确时不成立。→ 风险：accuracy-routing rate 曲线形态在真实数据下会变。
3. **「梯度 mask」粒度（勘误）**：实现只 mask **answer 侧**参数梯度（`train.py:132-137`），query 侧共享权重仍被不正确样本更新。论文 §3.2 逐字为「Gradients from the **incorrect answers** … are masked out」+ 目的句「avoid increasing the probability of an **incorrect answer**」——两处都指向 **answer 侧**，实现与其**逐字一致**，**并非窄化**。论文 §3.2 与 §5.4（"masking gradients on samples with `<UN>` tokens"）措辞有张力，以更具体、更机制化的 §3.2 answer 侧为准。
4. **置信分与正确率的对齐无理论保证**（note）：论文对 mask 设计只做经验验证；实现只有「easy 分高于 hard」的单调性单测（`test_train.py:38-42`），无「微调后 c 与 ŷ 正确率相关性」的端到端验收。→ 建议补该用例。
5. **数值不可比**：置信分数值取自离线小模型（合成/哈希特征），不可与论文 Llama3-8B/Mistral-7B 报告数值比较（README 第六节）。

## 建议（本轮不改）

- 接真实 `ConfidenceProvider`（`confidence.py:38`，返回 `<CN>`/`<UN>` 真实 logits/log-probs）即还原置信分精度，路由/训练代码不变。
- 与论文数值对齐需接真实基座 LM 自生成答案 + 真实 LM 微调（`features.py:15`、`train.py:79` 接口已就位）。
- 补「微调后置信分与正确率相关性」的经验验收用例，验证 mask 设计的下游收益假设。

## 修复记录（勘误）

- 2026-12-23：撤除 gap3 上一轮的「窄化复现 / 建议对齐 mask 粒度到整个样本」结论。据 `VERIFY.md` 汇总表 #4，论文 §3.2 逐字为「Gradients from the **incorrect answers** … are masked out」+「avoid increasing the probability of an **incorrect answer**」，两处均指向 **answer 侧**；实现 `train.py:132-137` 只 mask answer 侧梯度与其**逐字一致**，并非窄化。gap3 现改为「实现 answer 侧 mask 与论文 §3.2 逐字一致；§3.2 与 §5.4 措辞有张力，以 §3.2 的 answer 侧为准」。仅文档勘误，代码未改。