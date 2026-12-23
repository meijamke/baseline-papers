# Pro-Router VERIFY.md — 终核（以论文原文 arXiv 2608.28726 为唯一事实）

> 终核对象：`architectures/pro-router/` 的 `plan.md` / `views.md`（据论文）、`code-4plus1.md`（据代码），及上一轮 `REVIEW.md` 的结论。
> 事实基准：arXiv 2608.28726 全文（HTML 转文本，公式 alttext 为 LaTeX）。本组 raw/ 无独立 dump，故回 arXiv 原文逐字核对。
> 结论汇总：**「成本轴缺位（无货币成本）」结论成立；但上一轮 REVIEW 认可的「论文未给统一标量目标函数」为文档偏离论文——论文 Eq.1 给出了标量 gain 函数 G（吞吐导向，非质量-成本-延迟效用）。其余质量/延迟/特征/阈值引文全部逐字核实通过。**

## 汇总表

| # | 争议点 | 偏离类型 | 结论 |
|---|---|---|---|
| P1 | 「论文未给统一标量目标函数」（plan §1.6 / REVIEW §1） | 文档偏离论文 | 论文 Eq.1 给出标量 gain 函数 `G=ΣηL·L + ΣηS·S·s(a−λ(1−a))`（吞吐导向）；「无货币成本」仍成立 |
| P2 | 成本轴缺位 / 无货币成本 | 都不偏离 | 论文 Eq.1 的 λ 是抽象错误罚，非 $；全文无 $/token 定价 |
| P3 | RTT 吞吐保留 90–96% | 文档偏离论文（轻微） | 论文 200ms=90–95%、1000ms=90–96%；notes/plan 压缩为「90–96%」 |
| P4 | verifier 2–3ms vs scorer 47–119ms | 都不偏离 | 论文逐字 "adds 2 to 3 ms for our verifier…scorer baselines add 47 to 119 ms" |
| P5 | verifier 4 特征 + top-K=20 | 都不偏离 | 论文逐字 4 特征、K=20、`x_t=(ℓ_t,m_t,h_t,ρ_t)` |
| P6 | 2 层 transformer → sigmoid p | 都不偏离 | 论文 "two-layer transformer"、"mean pool and a sigmoid layer" |
| P7 | τ by calibration 固定 | 都不偏离 | 论文逐字 "threshold τ is fixed in advance by calibration on a validation pool" |
| P8 | pre-scorer TF-IDF+图像数+长度 logistic（只引导） | 都不偏离 | 论文逐字三特征 + "The pre-scorer is only guidance" |
| P9 | AUROC / AUARC / AUACC / PGR 公式 | 都不偏离 | 论文逐字定义与 PGR 公式一致 |
| P10 | 15 benchmarks + Qwen2.5-VL-7B/72B | 都不偏离 | 论文 "15 benchmarks"、"Qwen2.5-VL-7B"、"Qwen2.5-VL-72B" |
| P11 | AAAI 2027 | 无法判定（外部来源） | arXiv comments 无 AAAI；来源为作者 repo README/BibTeX（notes 已诚实标注） |
| P12 | REVIEW 4 个 gap（pre-scorer 未接入 / train·serving 未实测 / 权重不可迁移 / demo 合成） | 论文未规定 = 实现选择 / 外部实现委托 | 均属「官方实现 vs 本仓库薄封装」差异，非论文偏离 |

## 逐项展开

### P1 — 「论文未给统一标量目标函数」

- **论文原文**（§Problem Formulation，式(1)）："We formalize the routing objective by defining a **gain function** that encapsulates the inherent trade-offs among inference accuracy, response latency, and system resource utilization……The pipeline then gains: `G = Σ_{i=1}^{N_c} η_{L_i}L_i + Σ_{j=1}^{N_e} η_{S_j}S_j · s(a−λ(1−a))`"。
- **文档**：`plan.md:34`「论文**未给统一标量目标函数**」；`REVIEW.md:23`「论文「不提统一标量目标函数」已在 plan.md §1.6 诚实标注」。
- **结论**：**文档偏离论文**。论文明确给出标量目标（性能增益函数 G，式(1)，单位为有效吞吐 req/s），虽非「质量-成本-延迟」效用式，但「未给统一标量目标」不成立。上一轮 REVIEW 对 plan.md 该句的「诚实标注」背书错误。此点不影响「无货币成本轴」这一正确结论（见 P2）。

### P2 — 成本轴缺位 / 无货币成本

- **论文原文**：式(1) 的 λ 为 "each wrongly shipped answer incurs a penalty λ"（抽象错误罚，无 $ 单位）；全文「cost」均指计算/资源开销（如 "an order of magnitude smaller"、"computational overhead"），无 $/token 定价。
- **文档**：`plan.md:39`、`notes/2608.28726-Pro-Router.md:6` 称成本未定义/成本轴缺位。
- **结论**：**都不偏离**。论文确无货币成本定义；「accuracy-cost frontier 实为 PGR（质量回收比例）」由论文 §Experiments "For the accuracy-cost frontier we use the performance gap recovered (PGR)" 直接证实。

### P3 — RTT 吞吐保留（轻微文档偏离）

- **论文原文**（§Experiments）："The pipeline keeps **90 to 95%** of its un-delayed throughput at 200 ms and **90 to 96%** even at 1000 ms across the three models."。
- **文档**：`notes/2608.28726-Pro-Router.md:7`、`plan.md:42` 均写「RTT 0/200/1000ms 吞吐保留 90–96%」。
- **结论**：**文档偏离论文（轻微）**。原文区分 200ms（90–95%）与 1000ms（90–96%）两档；notes/plan 合并为单一区间「90–96%」，丢失 200ms 档上界。含义不冲突，但建议回填分档数值。

### P4 — verifier 延迟

- **论文原文**（§Experiments）："Producing the routing signal under a steady decode load **adds 2 to 3 ms** for our verifier. The scorer baselines **add 47 to 119 ms**"。
- **文档**：`plan.md:20`、`views.md:52`、`notes/2608.28726-Pro-Router.md:7` 一致。
- **结论**：**都不偏离**。

### P5 — verifier 4 特征 + top-K=20

- **论文原文**（§Method）："four features of each generated token：the log-probability of the emitted token y_t, the maximum probability, the negative entropy of the top-K probability mass, and the position fraction"；式(3)-(6) 定义 `ℓ_t, m_t, h_t(=−H_t), ρ_t(=t/T)`，`K=20`；"Stacking x_t=(ℓ_t,m_t,h_t,ρ_t)…gives X∈R^{T×4}"。
- **文档**：`plan.md:14`（`[chosen_logprob, max_prob, neg_entropy(top-20), position_frac]`）、`notes:4` 一致。
- **代码**：`contract.py:27-29` `N_FEATURES=4`、`TOP_LOGPROBS=20`（本仓库为官方契约移植）。
- **结论**：**都不偏离**。

### P6 — 2 层 transformer → sigmoid p

- **论文原文**：§Method "a transformer encoder applies the sequence interaction……followed by a **mean pool and a sigmoid layer** that outputs one confidence score"；§Ablation "our **two-layer transformer** achieves the best accuracy-throughput trade-off"。
- **文档**：`plan.md:19`、`views.md:70` 一致。
- **结论**：**都不偏离**。

### P7 — τ by calibration 固定

- **论文原文**（§Problem Formulation）："ships when p≥τ, where the threshold τ is **fixed in advance by calibration on a validation pool**"。
- **文档**：`plan.md:24`「τ 由 calibration 固定（论文只写 fixed by calibration，未给逐字公式）」。
- **结论**：**都不偏离**。论文确只给方向、未给 τ 的闭式（§Experiments 补「coverage-based rule…calibrating the threshold on a validation split」）。notes 存疑② 成立且文档已诚实标注。

### P8 — pre-scorer TF-IDF+图像数+长度 logistic（只引导）

- **论文原文**（§Method）："three cheap features: the **TF-IDF vector** of the prompt text, the **image count**, and the **prompt length**……The features pass through a trained logistic regression"；"The **pre-scorer is only guidance**; whether an answer ships is decided by the token-aware verifier"。
- **文档**：`plan.md:15`、`views.md:20/53`、`notes:10` 存疑③ 一致。
- **结论**：**都不偏离**。

### P9 — AUROC / AUARC / AUACC / PGR

- **论文原文**（§Experiments）："AUROC……；the correctness label……with area **AUARC**；the pairwise label……wins or ties against the large model’s response, with area **AUACC**"；`PGR = (acc_pipeline − acc_small model)/(acc_large model − acc_small model)`。
- **文档**：`plan.md:38/54`、`notes:5` 一致（PGR 公式逐字相符）。
- **结论**：**都不偏离**。

### P10 — 15 benchmarks + 模型

- **论文原文**：§Experiments "15 benchmarks"（9 单图 + 2 多图 + 4 文本）；"three small models, Qwen2.5-VL-7B, LLaVA-OneVision-7B, and Pixtral-12B……large model Qwen2.5-VL-72B"。
- **文档**：`plan.md:38`、`notes:5` 一致。
- **结论**：**都不偏离**。

### P11 — AAAI 2027

- **论文原文**：正文无 venue；arXiv comments 字段为 "9 pages, 7 figures, 2 tables. Code:…"（无 AAAI）。
- **文档**：`plan.md:3`「（AAAI 2027）」；`notes:3` 已诚实标注「据作者 repo README/BibTeX」。
- **结论**：**无法判定（原文未给）**。AAAI 2027 来源为作者 repo 元数据，论文原文/arXiv 元数据均未体现；notes 已如实注明出处，plan.md 建议同样注明「据作者 repo」以避免误读为论文自述。

### P12 — REVIEW 的 4 个 gap

- **项目**：① pre-scorer 未接入本仓库 adapter（`adapter.py:42` 直接走 verifier）；② train/serving 未实测（Ray/GPU 缺失）；③ verifier 权重只训于 Qwen2.5-VL-7B 不可迁移（官方 README）；④ demo 合成数据。
- **性质**：本仓库是「接入官方实现的薄封装」；①②③④ 均属「官方实现能力 vs 本仓库离线薄封装」的层面对应差异，论文未规定「必须以何种形式复现 pre-scorer/serving」。
- **结论**：**论文未规定 = 实现选择**。上一轮 REVIEW.md:55-61 的判定无事实错误。另注：论文 §Experiments 称 "a single pooled verifier trained on all 15 benchmarks"、并评测 3 个 small models；而官方释出权重「只训于 Qwen2.5-VL-7B 不可迁移」是**官方仓库与论文**的差异，非本仓库文档/代码问题，仅作上下文记录。