# PACE 终核 VERIFY.md（以论文原文为唯一事实）

> 终核工单 #95 组③。本文件**以论文原文（`raw/2609.10372-PACE.txt` 全文 + `raw/2609.10372-PACE.html` 的 LaTeX `alttext` 方程与正文）为唯一事实**，逐项复核上一轮 `REVIEW.md` 的审视结论。
> 只写本 `VERIFY.md`；不改 `REVIEW.md`/`plan.md`/`views.md`/`code-4plus1.md`/实现代码/共享汇总（文件隔离）。
>
> **偏离归类（四选一为主）**：文档偏离论文 / 代码偏离论文 / 都偏离 / 都不偏离（含「论文未规定=实现选择」与「无法判定，原文未给」，均写清是哪一种）。
> 方程取值来自 `raw/2609.10372-PACE.html` 的 `<math alttext="…">`（TXT 已剥离 MathJax），正文逐字引自 `raw/2609.10372-PACE.txt` 行号。

## 一、汇总表

| # | 争议点（REVIEW 原结论） | REVIEW 原判定 | 终核归类 | 结论 |
|---|---|---|---|---|
| P1 | plan.md 忠于论文（三级级联+联合 filler+波动缓存准入+口径） | ✅ 忠于论文 | 都不偏离 | 符合 |
| P2 | views.md 分层正确（据论文、未混入代码） | ✅ 分层正确 | 都不偏离 | 符合 |
| P3 | code-4plus1.md 与代码 file:line 全部命中 | ✅ 与代码一致 | 都不偏离 | 逐条复核命中 |
| P4 | 式(1) PTFR = t_emb+t_route+t_path | ✅ 一致 | 都不偏离 | 符合 |
| P5 | 式(2) PL = min(t_f,t_i)（filler 显示时）否则 t_i | ✅ 一致 | 都不偏离 | 符合 |
| P6 | 式(3) coverage cov(t_f,t_i) | ✅ 一致 | 都不偏离 | 符合 |
| P7 | 式(4) min E[PL] s.t. E[Q]≥Q0, E[C]≤C0 | ✅ 一致 | 都不偏离 | 符合 |
| P8 | 式(5) TTFT EWMA α=0.3，冷启动 1.5s | ✅ 一致 | 都不偏离 | 符合（1.5s 冷启动**原文在**） |
| P9 | 式(6) λ=clip(0.7·z(TTFT̂)+0.3·z(r)) | ✅ 一致 | 都不偏离 | 符合 |
| P10 | 式(7)/(8) cache∈[0.90,0.98]、direct∈[0.70,0.85] | ✅ 一致 | 都不偏离 | 符合 |
| P11 | 稳态门控 kill switch（60s 窗，hold=10，静态点 0.95/0.75） | ✅ 一致 | 都不偏离（数值） | 符合 |
| P12 | 门控 CV 统计量（REVIEW gap #3：实现用「相邻到达间隔 CV」） | ⚠️ 论文仅描述为 window CV | **代码偏离论文（轻度，统计量类型）** | 阈值 0.25 符合；统计量≠论文「rate CV」 |
| P13 | 式(9) filler 启动 s=1[P(inst)≤0.7]，N=32，先验 0.3 | ✅ 一致 | 都不偏离 | 符合 |
| P14 | 式(10) B=clip(β·TTFT̂−t_elapsed)，β=0.8，[0.2,1.2]s | ✅ 一致 | 都不偏离 | 符合 |
| P15 | 式(11) 波动缓存准入 TTL_v=3600s | ✅ 一致 | 都不偏离 | 符合 |
| P16 | 三级级联 + filler 投机启动/即时取消 | ✅ 一致 | 都不偏离 | 符合 |
| P17 | 无离线拟合参数 | ✅ 一致 | 都不偏离 | 符合（原文在） |
| P18 | 降级项：真实编码器→HashingScoreProvider | 降级（fidelity） | 论文未规定=实现选择（离线替身） | 属实，非伪造 |
| P19 | 降级项：在线 TTFT/到达率→合成时间序列 | 降级 | 论文未规定=实现选择 | 属实 |
| P20 | 降级项：真实 filler→ConstantFiller(0.4) | 降级 | 都不偏离（0.4s=原文 worked example） | 属实 |
| P21 | 降级项：真实 Q/C 不计算 | 降级 | 论文未规定=实现选择（离线） | 属实，接口保留 |
| P22 | gap #1 真实 Q/C 不计算（式(4) 只留接口） | gap | 都不偏离（式(4) 结构保留） | 属实 |
| P23 | gap #2 波动分类器是领域特定正则 | gap | 都不偏离（原文即「lexical prior/regex」） | 属实 |
| P24 | gap #4 filler 首帧固定 0.4s | gap | 都不偏离（原文 worked example） | 属实 |

## 二、逐项展开

### P1–P3 三份已有文档审视结论

**论文原文**：三级级联+联合 filler+波动缓存准入见 §III-B/C/D/E；口径（质量 LLM-as-judge、成本 token/$、延迟独立轴）见 §IV-C 与引言（见 P7/P8 引文）。
**文档**：`plan.md:7-43`（算法/口径）、`views.md:11-64`（系统上下文/数据视角/决策）、`code-4plus1.md:29-34`（模块 file:line）。
**代码**：`implementations/pace/pace/`（`latency.py`/`load.py`/`thresholds.py`/`filler.py`/`cache.py`/`scores.py`/`router.py`）。
**结论**：**都不偏离**。plan 忠于论文、views 未混入代码、code-4plus1 的 file:line 逐条命中（复核 `latency.py:26/40/45/52/64`、`load.py:29/58/63/78`、`thresholds.py:36/72/134`、`filler.py:27/39/63/77/81`、`cache.py:35/50`、`scores.py:21/35`、`router.py:20/34/93/101`，全部命中、无错行）。

### P4 式(1) PTFR

**论文原文**：`raw/...html` alttext `\mathrm{PTFR}(q)=t_{\mathrm{emb}}+t_{\mathrm{route}}+t_{\mathrm{path}}`；`raw/...txt:255-256` *"Requests arrive as a stream … informative first response time is (1)"*。
**代码**：`latency.py:40-42` `ptfr = elapsed_s + t_path`（`elapsed_s` 即 `t_emb+t_route`，见 `types.py:50` docstring）。
**结论**：**都不偏离**。`ptfr` 以 `elapsed_s` 合并 `t_emb+t_route` 是忠实转写。

### P5 式(2) PL

**论文原文**：alttext `\mathrm{PL}(q)=\min(t_f,t_i)\ \text{if a filler is shown, else }t_i`。
**代码**：`latency.py:45-49` `perceived_latency` 三元分支。
**结论**：**都不偏离**。

### P6 式(3) coverage

**论文原文**：alttext `\mathrm{cov}(t_f,t_i)=\{t_f\ \text{if }t_f\le t_i\ \text{(filler first)};\ t_i\ \text{otherwise}\}`；`txt:260` *"we say the filler covers the waiting window when (3)"*。
**代码**：`latency.py:52-54` `coverage = t_f if t_f <= t_i else t_i`。
**结论**：**都不偏离**。

### P7 式(4) 约束规划

**论文原文**：alttext `\min_{\pi,\phi}\mathbb{E}[PL(q)]\ \text{s.t.}\ \mathbb{E}[Q(q)]\geq Q_0,\ \mathbb{E}[C(q)]\leq C_0`；`txt:263-264` *"The serving objective is the constrained program (4)"*。
**代码**：`latency.py:64-66` `constraints_satisfied = mean_quality >= q0 and mean_cost <= c0`。
**结论**：**都不偏离**。结构保留；Q/C 真实值离线不可得（见 P21/P22）。

### P8 式(5) TTFT EWMA + 冷启动 1.5s

**论文原文**：alttext `\widehat{TTFT}_n=\widehat{TTFT}_{n-1}+\alpha(TTFT_n-\widehat{TTFT}_{n-1})`、`\alpha=0.3`；正文 §III-C *"…(5) with α=0.3, **initialized at 1.5 s as a cold-start prior**"*。
**代码**：`load.py:35-36` `alpha=0.3, ttft_init=1.5`；`load.py:58-61` EWMA 更新。
**结论**：**都不偏离**。「冷启动 1.5s」**原文明确在**，非编造。

### P9 式(6) 负载指数

**论文原文**：alttext `\lambda=\operatorname{clip}(0.7 z(\widehat{TTFT})+0.3 z(r))\in[0,1]`；`txt:307-308` *"The 0.7/0.3 weighting reflects…"*。
**代码**：`load.py:78-82` `load_index`（`w_ttft=0.7, w_rate=0.3`，锚 `[1,4]`s / `[0,8]`req/s）。
**结论**：**都不偏离**。

### P10 式(7)/(8) 阈值仿射调制

**论文原文**：alttext `\theta_{\mathrm{cache}}\in[0.90,0.98]`、`\theta_{\mathrm{direct}}\in[0.70,0.85]`、`\theta^{\mathrm{lo}}_{\mathrm{cache}}=0.90,\ \theta^{\mathrm{hi}}_{\mathrm{cache}}=0.98,\ \theta^{\mathrm{lo}}_{\mathrm{direct}}=0.70,\ \theta^{\mathrm{hi}}_{\mathrm{direct}}=0.85`。
**代码**：`thresholds.py:28-33`（`cache_lo/hi`、`direct_lo/hi`）、`thresholds.py:36-40` `adaptive_thresholds`。
**结论**：**都不偏离**。

### P11 稳态门控（60s 窗、三触发器、hold=10、静态点 0.95/0.75）

**论文原文**：§III-C *"…driven by three triggers on **60 s-window statistics** (rate-regime change `r_w/r_{w-1}\notin[2/3,1.5]`, load fluctuation `F_w>0.25` in the window coefficient of variation (CV), and latency-pressure change `|\lambda_w-\lambda_{w-1}|>0.05`), with a hold period of `H` windows after the last trigger (`H=10`, ten minutes). When … `H` consecutive windows the gate closes (static): both thresholds pin at the deployed operating point (**0.95/0.75**)…"*。
**代码**：`thresholds.py:83-93`（`window_s=60, hold=10, rate_ratio=(2/3,1.5), cv_threshold=0.25, lambda_delta=0.05`）、`thresholds.py:32-33`（`static_cache=0.95, static_direct=0.75`）。
**结论**：**都不偏离**（数值全命中）。

### P12 门控 CV 统计量（REVIEW gap #3，本组唯一轻微代码偏离）

**论文原文**：§III-C 触发器之一为 *"load fluctuation `F_w>0.25` in the **window coefficient of variation (CV)**"*；§IV-F 又说 *"The trigger thresholds sit far above measured stationary jitter (**trailing-window rate CV** ≤ 0.16 at the 99th percentile under constant load…)"*。
**代码**：`thresholds.py:52-60` `cv_gaps` = 「窗口内**相邻到达间隔**的 CV」；`thresholds.py:86` `cv_threshold=0.25`。
**文档**：`README.md:78` 已声明「按窗口内相邻到达间隔的 CV 计算（论文仅描述为 window CV，未给精确统计量）」；`REVIEW.md:48` 同。
**结论**：**代码偏离论文（轻度，统计量类型）**。阈值数值 0.25 符合原文 `F_w>0.25`；但统计量——论文措辞是「window/rate CV」（`trailing-window rate CV`），代码实现的是「相邻到达间隔 CV」（对 Poisson 到达，间隔 CV≈1，与 rate CV≈1/√(λW) 差异显著，会使波动触发器几乎恒触发）。REVIEW 称「论文仅描述为 window CV」不完整：论文另有 `trailing-window rate CV` 限定其为「速率」CV。README 已诚实声明，但应视为统计量解释与论文不一致，而非「未规定」。

### P13 式(9) filler 启动

**论文原文**：alttext `s=\mathbb{1}[P(\text{inst})\leq 0.7]`；§III-D *"the fraction of instant paths (L0 or L1) among the last `N=32` routing decisions, `P(inst)`, with a conservative cold-start prior of **0.3**. When `P(inst)>0.7`…"*。
**代码**：`filler.py:55-60`（`inst_prior=0.3, window_n=32, inst_threshold=0.7`）、`filler.py:70-75` `inst_prob`、`filler.py:77-79` `launch`。
**结论**：**都不偏离**（N=32、先验 0.3、阈值 0.7 原文全在）。

### P14 式(10) 等待预算

**论文原文**：alttext `B=\operatorname{clip}(\beta\widehat{TTFT}-t_{\mathrm{elapsed}},B_{\min},B_{\max})`、`\beta=0.8,\ B_{\min}=0.2,\ B_{\max}=1.2`。
**代码**：`filler.py:58-60`（`beta=0.8, budget_min=0.2, budget_max=1.2`）、`filler.py:81-84` `budget`。
**结论**：**都不偏离**。

### P15 式(11) 波动缓存准入

**论文原文**：alttext `\text{store}(q,a):\{\text{reject},\ \text{vol}(q)=\text{volatile}\wedge\text{deny};\ \text{insert with TTL}_v,\ \text{volatile};\ \text{insert LRU/LFU},\ \text{stable}\}`、`\mathrm{TTL}_{v}=3600`；`txt:380-383` *"a lexical prior (a regular expression over volatility-indicative tokens) assigning (11) with the default volatile TTL"*。
**代码**：`cache.py:56`（`ttl_volatile=3600.0`）、`cache.py:67-77` `store`/`_expired`。
**结论**：**都不偏离**。

### P16 三级级联 + filler 投机启动/即时取消

**论文原文**：`txt:78-82`（L0/L1/L2 三级）、`txt:294-296` *"The filler is **speculative**: launched before the routing outcome is known and cancelled if an instant path answers…"*。
**代码**：`router.py:93-98` `_cascade`；`router.py:62-66`（先 `launch` 后 `shown = s and level is LLM`）。
**结论**：**都不偏离**。

### P17 无离线拟合参数

**论文原文**：`txt:317-318` *"no parameters are fitted offline"*。
**代码**：`router.py:4-5` docstring（*"no parameters are fitted offline"*）。
**结论**：**都不偏离**。

### P18–P21 降级项（fidelity 边界）

- **P18** 真实编码器/向量库/检索器 → `HashingScoreProvider`（`scores.py:35-62`）：论文 §III-G 用 *"Qdrant with cosine similarity over a 1024-dimensional embedding model"*（`txt:445`）；离线替身是 hash 余弦。**论文未规定=实现选择**（README §3 已声明无语义）。
- **P19** 在线 TTFT/到达率 → 合成序列（`data.py:55/71`）：**论文未规定=实现选择**（离线）。
- **P20** 真实 filler → `ConstantFiller(0.4)`（`filler.py:39-50`）：0.4s 来自原文 worked example *"a filler emitted at 0.4 s … with `\widehat{TTFT}=2.0` s"*（§III-A）。**都不偏离**（0.4s=原文示例值）。
- **P21** 真实 Q/C 不计算，仅保留 `constraints_satisfied`（`latency.py:64`）：**论文未规定=实现选择**（离线；Q=LLM-judge、C=token 计数需 bench 注入）。

### P22–P24 gap 复核

- **P22**（gap #1）式(4) 约束判定只留接口：式(4) 结构保留，真实 Q/C 待 bench 注入。**都不偏离**（非论文偏离，是离线 fidelity）。
- **P23**（gap #2）波动分类器是领域特定正则（`cache.py:22-39` `price/promotion/discount/…`）：论文 C4 即 *"lexical prior classifies queries as volatile (price, promotion, …)"*（`txt:138`）。**都不偏离**（原文就是领域词典）。
- **P24**（gap #4）filler 首帧固定 0.4s（`filler.py:46`）：同 P20，0.4s 是原文 worked example 值。**都不偏离**。

## 三、终核总评

PACE 的 REVIEW 结论**整体忠实**：式(1)–(11) 全部参数值（α=0.3、冷启动 1.5s、0.7/0.3、[0.90,0.98]/[0.70,0.85]、60s 窗、[2/3,1.5]、F_w>0.25、|Δλ|>0.05、hold=10、静态点 0.95/0.75、N=32、先验 0.3、β=0.8、[0.2,1.2]s、TTL=3600s、0.4s worked example）均能在论文原文（HTML 方程 `alttext` + TXT 正文）逐字溯源，**无编造**。

唯一需纠正的归类是 **P12**：REVIEW gap #3 把门控 CV 统计量表述为「论文仅描述为 window CV、未逐字定义」，但论文原文另有 `trailing-window rate CV` 限定其为**速率** CV；代码的「相邻到达间隔 CV」是**统计量类型的偏离**（阈值 0.25 本身符合），应归类为「代码偏离论文（轻度）」，而非「论文未规定」。其余各项（含 4 处降级项、4 处 gap）结论均与论文一致，属「都不偏离」或「论文未规定=实现选择（离线 fidelity）」，无文档/代码对论文的实质性偏离。
