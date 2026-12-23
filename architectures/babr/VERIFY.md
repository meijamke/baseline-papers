# BABR VERIFY.md — 终核（以论文原文 arXiv 2612.02027 为唯一事实）

> 终核对象：`architectures/babr/` 的 `plan.md` / `views.md`（据论文）、`code-4plus1.md`（据代码），及上一轮 `REVIEW.md` 的结论。
> 事实基准：arXiv 2612.02027 全文（HTML 转文本，公式 alttext 为 LaTeX）。本组 raw/ 无独立 dump，故回 arXiv 原文逐字核对。
> 结论汇总：**上一轮 REVIEW「论文侧忠于论文、无编造」的结论成立；全部质量/成本/延迟/理论引文逐字核实通过。仅发现 1 处轻微文档偏离（人工成本倍率集合 m 被压缩为「0.1,…,10」，原文是 8 个离散值）。REVIEW 的 4 个「gap/降级项」均属「论文未规定 = 实现选择」或「官方码 vs 本仓库实现」的差异，非论文偏离。**

## 汇总表

| # | 争议点 | 偏离类型 | 结论 |
|---|---|---|---|
| B1 | 人工 deferral 成本倍率集合 m | 文档偏离论文（轻微） | 论文为 8 个离散值 `{0.1,0.25,0.5,0.75,1,1.5,2,10}`；notes/plan 写成 `{0.1,…,10}`（端点正确、中段被压缩） |
| B2 | 质量定义 exact match 引文 | 都不偏离 | 论文逐字 "exact option-letter match on MMLU and normalized exact match on HotpotQA" |
| B3 | 轨迹成本口径 + A10 GPU-seconds + r_A10=$0.203 | 都不偏离 | 三处逐字核实通过 |
| B4 | h=m·c_GPT + "deployment scenario" 引文 | 都不偏离 | 论文逐字 "deployment scenario rather than a claimed universal monetary cost" |
| B5 | GPT-5.4 价格 $2.50/$15.00 per M tokens | 都不偏离 | 论文逐字 `r_in=$2.50, r_out=$15.00 per million tokens` |
| B6 | 延迟未定义（仅 intro 一句） | 都不偏离 | 论文全文 latency 仅 intro 一句 "differ markedly in capability, latency, and cost"，不进成本/约束/目标 |
| B7 | selective risk ≤α + automation coverage ≥κ | 都不偏离 | 论文 "upper bound on selective risk and a lower bound on automation coverage" |
| B8 | Theorem 1/2/3 三类理论保证 | 都不偏离 | 论文三定理标题逐字对应 |
| B9 | 模型清单（3B/14B/70B/GPT-5.4）与 4-bit A10 | 都不偏离 | 论文 "Llama-3.2-3B → Qwen3-14B → Llama-3.3-70B → GPT-5.4"、"4-bit quantized on four NVIDIA A10 GPUs" |
| B10 | AAAI 2027 | 都不偏离（metadata 溯源） | 论文正文无 venue，但 arXiv comments 字段逐字 "Accepted to the Main Technical Track of AAAI 2027" |
| B11 | REVIEW 4 个降级/gap 项 | 论文未规定 = 实现选择 | logistic C / 分流比例 / 合成标定 / 延迟缺失 均为实现差异，非论文规定项 |

## 逐项展开

### B1 — 人工成本倍率集合 m（新发现，轻微文档偏离）

- **论文原文**（Supplementary §S3.2）：`h = m·c_GPT,  m ∈ {0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 10}`。
- **文档**：`notes/2612.02027-BABR.md:6` 与 `plan.md:40` 均写 `m∈{0.1,…,10}`。
- **结论**：**文档偏离论文（轻微）**。原文是 8 个离散取值（含 0.25/0.75/1.5），notes/plan 用 `{0.1,…,10}` 省略中间值、易被读成连续区间。端点 0.1 与 10 正确，不属编造，但建议回填完整离散集合。

### B2 — 质量定义

- **论文原文**（§Experiments，逐字）："Correctness is defined by **exact option-letter match on MMLU and normalized exact match on HotpotQA**."。
- **文档**：`notes/2612.02027-BABR.md:5`、`plan.md:39` 引文逐字一致。
- **结论**：**都不偏离**。

### B3 — 轨迹成本口径 + A10 GPU-seconds + r_A10=$0.203

- **论文原文**：§Introduction "the cumulative trajectory cost incurred before the system produces a final automated response or defers the query to a human reviewer"；§S3.2 "aggregate GPU-seconds"、"r_A10 = **$0.203** per A10 GPU-hour"。
- **文档**：`plan.md:40`、`views.md:59` 引文一致。
- **结论**：**都不偏离**。

### B4 — h=m·c_GPT 的「部署场景」性质

- **论文原文**（§S3.2，逐字）："Thus h represents a **deployment scenario rather than a claimed universal monetary cost of human review**."。
- **文档**：`notes/2612.02027-BABR.md:6`、`plan.md:40` 引文一致。
- **结论**：**都不偏离**。

### B5 — GPT-5.4 价格

- **论文原文**（§S3.2）："r_in = **$2.50** and r_out = **$15.00** per million tokens, respectively"。
- **文档**：`notes/2612.02027-BABR.md:6`「$2.50/$15.00 per M tokens」一致。
- **结论**：**都不偏离**。

### B6 — 延迟未定义

- **论文原文**：全文 "latency" 仅出现于 §Introduction "available models **differ markedly in capability, latency, and cost**" 一处；成本/约束/目标均不含延迟项。
- **文档**：`notes/2612.02027-BABR.md:7`、`plan.md:41` 均如实标注「延迟未定义」。
- **结论**：**都不偏离**（论文未定义延迟，文档如实标注，未补造）。

### B7 — 约束口径

- **论文原文**：§Introduction "minimize the expected trajectory cost subject to an **upper bound on selective risk and a lower bound on automation coverage**"；§Experiments `α`（MMLU 0.10 / HotpotQA 0.20）、`κ∈{30,50,70}%`。
- **文档**：`plan.md:27`、`views.md:60` 一致。
- **结论**：**都不偏离**。

### B8 — Theorem 1/2/3

- **论文原文**：§Theory "Theorem 1 (**Structured action regions**)"、"Theorem 2 (**Within-class population cost near-optimality**)"、"Theorem 3 (**One-shot risk and coverage certification**)"。
- **文档**：`plan.md:33-35`（结构分区 / 近最优 / 有限样本证书）一致。
- **结论**：**都不偏离**。

### B9 — 模型清单与硬件

- **论文原文**（§Experiments）："Llama-3.2-3B → Qwen3-14B → Llama-3.3-70B → GPT-5.4"；"Local models are 4-bit quantized on four NVIDIA A10 GPUs"。
- **文档**：`plan.md:43`、`views.md:22-25` 一致。
- **结论**：**都不偏离**。

### B10 — AAAI 2027

- **论文原文**：正文无 venue 标注；但 arXiv 元数据 comments 字段逐字 "Accepted to the Main Technical Track of AAAI 2027"。
- **文档**：`plan.md:3`「（AAAI 2027 主赛道）」。
- **结论**：**都不偏离**（可溯源至 arXiv comments 元数据，非凭空标注）。

### B11 — REVIEW 的 4 个 gap/降级项

- **项目**：① logistic C 弃 CV（`models.py:34` 固定 C=1.0）；② 分流比例改 fractions（`router.py:43`）；③ 合成标定集（`synthetic.py:105`）；④ 延迟缺失（论文未定义）。
- **性质**：①—③ 是「官方参考实现 vs 本仓库纯 numpy 复现」的工程选择，论文未规定 logistic 正则/CV、分流比例、标定集构成；④ 论文本身未定义延迟，代码不建模延迟与论文一致。
- **结论**：**论文未规定 = 实现选择**（①②③）；**都不偏离**（④）。上一轮 REVIEW.md:68-73 的判定无事实错误，仅 ①②③ 属「实现选择」而非「论文偏离」。
