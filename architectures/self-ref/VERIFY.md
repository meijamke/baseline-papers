# Self-REF 终核（VERIFY）— 以论文原文复核 REVIEW

> 依据：论文原文 `raw/self-ref.txt`（arXiv 2410.13284 v3，全文 dump）为**唯一事实**。
> 本文件逐项复核上一轮 `REVIEW.md` 的结论（符合项 / 降级项 / gap），每条给出三方证据
> （论文原文引用 / 文档 `file:line` / 代码 `file:line`）与偏离归类。只写本文件，
> 不改 `REVIEW.md`/实现代码/共享汇总。复核时间 2026-12-23。
>
> 本组重点疑点（工单指定）：论文 §3.2「gradients from incorrect answers are masked out」
> 的掩码粒度 —— 见逐项 4。结论：**answer 侧（论文逐字支持），实现不窄化，REVIEW 的「窄化」
> 定性本身误读了论文粒度**。

## 汇总表

| # | 争议点 / REVIEW 结论 | 偏离类型 | 结论 |
|---|---|---|---|
| 1 | 连续置信分 `c = P(<CN>)/(P(<UN>)+P(<CN>))`（§3.2） | 都不偏离 | 逐字一致（log-space 等价实现） |
| 2 | `<CN>`/`<UN>` token 语义（§3.1） | 都不偏离 | 逐字一致 |
| 3 | Algorithm 1 步(i) 自生成答案 ŷ + 正确性标注 | 都不偏离 | 合成降级、无伪造 |
| 4 | **§3.2 梯度 mask 粒度（工单重点）** | **都不偏离（实现忠实 §3.2 逐字）；REVIEW「窄化」为误读** | 论文 §3.2 逐字=「incorrect answers」answer 侧；实现 answer 侧 mask 与之一致 |
| 5 | 低置信路由到云（§5.1/§3.3） | 都不偏离 | 逐字一致 |
| 6 | 低置信拒答 abstain（§4.2/Figure 3） | 都不偏离 | 逐字一致 |
| 7 | routing rate = 路由到云比例（Figure 2） | 都不偏离 | 逐字一致 |
| 8 | 报告字段（成本/延迟）不计入决策 | 都不偏离 | 与论文 §6 口径一致 |
| 9 | 降级项（真实 LM 置信/自生成/微调 → 接口+合成） | 都不偏离（论文未规定离线替身=实现选择） | 诚实降级 |
| 10 | gap1：路由+拒答次序论文未逐字定义 | 论文未规定（实现选择） | REVIEW 判定正确 |
| 11 | gap2：合成语料「云恒正确」 | 论文未规定（实现选择，合成降级） | REVIEW 判定正确 |
| 12 | gap4：置信分-正确率对齐无理论保证 | 都不偏离（论文仅经验验证） | REVIEW 判定正确 |
| 13 | gap5：数值不可比 | 都不偏离（fidelity 边界） | REVIEW 判定正确 |

## 逐项展开

### 1. 连续置信分 `c = P(<CN>)/(P(<UN>)+P(<CN>))`（§3.2 confidence score extraction）

**论文原文**（§3.2 "Confidence Score Extraction"）：
> "one can extract a continuous confidence score c by getting the token probability of `<CN>`,
> normalized over the sum of the `<UN>` and `<CN>` token probabilities"
> （即 `c = P(<CN>) / (P(<UN>) + P(<CN>))`）。

**代码**：`confidence.py:49-57` `confidence_score`（`ConfidenceTerms` 取 `<CN>`/`<UN>` logit 或
log-prob，log-space 计算 `1/(1+e^{un−cn})` 或 `e^{cn−un}/(1+e^{cn−un})`）。`confidence.py:29-31`
注释说明两者（logit 或 log-prob）经二路 softmax 归一后结果相同。`confidence.py:21-22`
`CN_TOKEN/UN_TOKEN`。

**结论**：**都不偏离**。二路 softmax 归一化与论文「`<CN>` 概率 / (`<UN>`+`<CN>` 概率和)」逐字等价。

### 2. `<CN>`/`<UN>` token 语义（§3.1）

**论文原文**（§3.1 "Problem Setup and Notation"）：
> "confident token `<CN>` should be generated when a model is confident that its prediction is
> correct (i.e., `ŷ=y`), and unconfident token `<UN>` should be generated when a model is not
> confident that its prediction is correct (i.e., `ŷ≠y`)."

**代码**：`confidence.py:21-22`；`train.py:91-92`（`labels[i]` True→`<CN>`, False→`<UN>`）。

**结论**：**都不偏离**。

### 3. Algorithm 1 步(i)：自生成答案 ŷ + 正确性标注

**论文原文**（§3.2, Algorithm 1）：基座模型自生成答案 `ŷ`，按 `ŷ=y`（正确→`<CN>`）/
`ŷ≠y`（错误→`<UN>`）标注。注意标注对象是**模型自生成的答案 ŷ**，而非 ground-truth 答案本身。

**代码**：`synthetic.py:80-117` `make_synthetic_data`（合成 query 词面编码难度 →
`is_correct` → 自生成 local answer；`synthetic.py:105-106`）。

**结论**：**都不偏离（合成降级）**。离线无需真实基座 LM，用词面难度构造自生成答案的
正确性标签，README 已标注边界。REVIEW 判定正确。

### 4. §3.2 梯度 mask 粒度（工单重点疑点）

**论文原文**（§3.2 "Self-REF Fine-tuning" 逐字，`raw/self-ref.txt:92`）：
> "Gradients from the **incorrect answers** in the unconfident samples are masked out,
> to avoid increasing the probability of an **incorrect answer** given a query"

另有 §5.4 消融的宽松复述（`raw/self-ref.txt:175`）：
> "by masking gradients on **samples with `<UN>` tokens**, we prevent the model from learning
> spurious patterns based on uncertain inputs."

**文档**：`REVIEW.md:37`（gap3）把论文读作「通常指整个不正确样本的梯度/损失被 mask」、
把实现判为「窄化解释」；`notes/2410.13284-Self-REF.md:28` 的引述（「错误答案的梯度被 mask」）则更贴近原文。

**代码**：`train.py:132-137`：
```
if ok or not mask_incorrect:   # ok=True 才累积 answer 侧梯度
    ga_cn[ai] += g_cn
    ga_un[ai] += g_un
```
即：对**不正确答案样本**，只 mask **answer 侧参数**（`a_cn/a_un`，每答案 token 一个标量）的梯度，
query 侧 `w_cn/w_un` 与 bias 仍更新（`train.py:127-131`）。`train.py:5-8` docstring 明确写
"*answer-side* parameter group whose gradient is masked for incorrectly-answered samples"。

**结论 / 归类**：**都不偏离**——实现与论文 §3.2 逐字一致，REVIEW 的「窄化」定性是对论文粒度的误读。
理由：
1. §3.2 的机制性原文是 "Gradients from the **incorrect answers** … are masked out"，且目的句是
   "avoid increasing the probability of an **incorrect answer** given a query"——两处都指向
   **answer 侧**（答案 token），不是「整个样本」。
2. §5.4 的 "samples with `<UN>` tokens" 是消融节里的**宽松复述**，与 §3.2 的机制性描述存在
   论文内部措辞张力；实现选择的是更具体、更机制化的 §3.2 原文读法（answer 侧）。
3. 因此实现**不构成窄化**；反而是 REVIEW gap3 把它升级为「应 mask 整个不正确样本」，
   这偏离了 §3.2 的逐字表述。唯一诚实的保留项是：§3.2 与 §5.4 措辞不完全一致（论文内部
   有此张力），接真实因果 LM 时应以 §3.2 的「answer 侧」为准，也即当前实现已对齐。

### 5. 低置信路由到云（§5.1 / §3.3）

**论文原文**：§1 "seeking a second opinion (e.g. by routing to a more costly LLM)"；
§3.3 "answers where the smaller fine-tuned LLM is uncertain … are routed to the larger model"；
§4.2 "routing decisions are determined by thresholding the normalized probability of the `<CN>`
confidence token …"。

**代码**：`router.py:78-83`（`c >= route_threshold → local`、否则 cloud）；`routing.py:60`
（`to_cloud = [s < t for s in scores]`，低置信 → 云）。

**结论**：**都不偏离**（低置信 → 云，方向一致）。

### 6. 低置信拒答 abstain（§4.2 / Figure 3）

**论文原文**（§4.2 "Confidence-based Rejection Learning Task"）：构造 50% 情形删去正确选项的评测集、
按置信阈值拒答；§5.2 用 ROC（TPR vs FPR，Figure 3）刻画「拒答召回 vs 误拒」权衡。

**代码**：`router.py:82-83`（`c < abstain_threshold → abstain`）；`routing.py:90-126`
`abstention_roc`（TPR/FPR）。

**结论**：**都不偏离**。

### 7. routing rate = 路由到云比例（Figure 2 横轴）

**论文原文**：Figure 2 "Overall accuracy vs. routing rate"（routing rate = 路由 70B 的比例；
§5.1 "confidence-based routing of just 39% of queries…"）。

**代码**：`routing.py:60-71`（`routing_rate = n_cloud/n`，第 71 行）。

**结论**：**都不偏离**。

### 8. 报告字段（成本/延迟）不计入决策

**论文原文**（§6）：
> "we measure cost primarily in terms of GPU hours and latency, excluding network transmission time
> between models"

（成本口径 = GPU hours + latency 的复合，但论文无逐 token 价格/无量化目标函数；置信路由决策只由
`c` 阈值驱动）。

**代码**：`models.py:25-35` `cost_per_token`/`seconds_per_step` 注释为 "reporting only … not part of
the paper's decision rule"；`synthetic.py:50-59` `make_default_candidates` 仅填报告值。

**结论**：**都不偏离**（REVIEW 判定正确）。成本口径属「复合（含 latency）」且无价格模型，
实现以报告字段如实保留、不进决策。

### 9. 降级项三件套（真实 LM 置信 / 自生成答案 / 微调 → 接口 + 合成）

**论文原文**：真实小 LLM（Llama3-8B-Instruct / Mistral-7B-Instruct）自生成答案、`<CN>`/`<UN>`
token 概率、LoRA 微调（§4.2 Implementation Details）。

**代码**（`file:line`）：
- `confidence.py:38` `ConfidenceProvider` 接口 / `confidence.py:60` `SyntheticConfidenceProvider`；
- `synthetic.py:80` `make_synthetic_data`（合成自生成答案）；
- `train.py:79` `fit`（哈希 n-gram 特征 + 双 logit 全批量 CE）、`features.py`（哈希特征）。

**结论**：**都不偏离**（论文未规定离线替身=**实现选择**；接口已就位、README 已标注、无伪造）。
REVIEW 判定正确。

### 10. gap1：路由+拒答次序论文未逐字定义

**论文原文**：§5.1 路由（accuracy vs routing rate，Figure 2）与 §4.2/Figure 3 拒答（TPR vs FPR）
是两套独立评测（不同评测集），论文未给同一置信分上「先路由还是先拒答」的统一分支。

**代码**：`router.py:56-90` 固定次序 `c>=route_threshold→local`、`c>=abstain_threshold→cloud`、
否则 abstain，且要求 `0<=abstain_threshold<=route_threshold<=1`（`router.py:73-74`）。

**结论**：**论文未规定（实现选择）**，实现已声明为语义一致的合理选择。REVIEW 判定正确。

### 11. gap2：合成语料「云恒正确」

**代码**：`synthetic.py:111-112`（`cloud_answer=REFERENCE` 恒为正确；`synthetic.py:7` docstring
声明 "larger cloud model is treated as always-correct"）。

**结论**：**论文未规定（实现选择，合成降级）**。真正的云模型（Llama3-70B）非恒正确，
故合成下「路由上云不降准确率」的单调性（`tests/test_sweep.py`）在真实数据下不成立；
REVIEW 已如实标注该风险。

### 12. gap4：置信分-正确率对齐无理论保证

**论文原文**：§5.4 仅做经验消融（"we find that applying gradient masking consistently improves
routing task accuracy"，Figure 4），无理论保证。

**结论**：**都不偏离**（论文本就只走经验验证）。REVIEW「无理论保证」判定正确。

### 13. gap5：数值不可比

**结论**：**都不偏离**（fidelity 边界）。合成/哈希特征远小于论文真实 LM，报告的置信分数值
与 Llama3-8B/Mistral-7B 论文数值不可比，README 第六节已标注。

---

**终核总结**：Self-REF 实现与文档的算法实质（置信分公式、`<CN>`/`<UN>` 语义、自生成标注、
**answer 侧梯度 mask**、低置信路由/拒答、routing rate）全部忠实论文。**需要纠正 REVIEW 的
gap3**：§3.2 逐字为 answer 侧粒度（"incorrect **answers**"），实现 answer 侧 mask 是忠实复现、
**并非窄化**；REVIEW 把论文误读为「整个不正确样本」并据此建议「对齐 mask 粒度」，应予撤销。
其余 gap（路由/拒答次序、云恒正确、无理论保证、数值不可比）均为已声明的实现选择或合成降级。