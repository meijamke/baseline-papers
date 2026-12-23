# Hybrid-LLM 终核（VERIFY）— 以论文原文复核 REVIEW

> 依据：论文原文 `raw/hybrid-llm.html`（arXiv 2404.14618，全文 dump）为**唯一事实**。
> 本文件逐项复核上一轮 `REVIEW.md` 的结论（符合项 / 降级项 / gap），每条给出三方证据
> （论文原文引用 / 文档 `file:line` / 代码 `file:line`）与偏离归类。只写本文件，
> 不改 `REVIEW.md`/实现代码/共享汇总。复核时间 2026-12-23。
>
> 关键事实来源定位：该文正文以 LaTeXML HTML 形式保存，式号（`S3.E1`…`S3.E4`）与
> 行内无号公式（`S3.SS1.p1.m1` 等）在 `raw/hybrid-llm.html` 中可直接核对；`raw/hybrid-llm.txt`
> 为去公式文本 dump（式号处仅剩 `(1)`…`(4)` 占位），不可用于核对公式本身。

## 汇总表

| # | 争议点 / REVIEW 结论 | 偏离类型 | 结论 |
|---|---|---|---|
| 1 | REVIEW「符合项」把三种训练标签标为「式(1)/(2)/(3)」 | **文档偏离论文（式号指认）+ 代码注释偏离论文（式号）** | 论文中三种标签公式均**无式号**（行内公式）；式(1)/(2)/(4)=BCE 损失、式(3)=t* 网格搜索目标。公式**内容**忠实，但**式号归属错误** |
| 2 | 确定式标签 `y_i^det=𝟙[q(S)≥q(L)]` | 都不偏离（公式内容逐字一致） | 见 #1 式号纠正 |
| 3 | 概率式标签 `y_i^prob=E[𝟙[q(S)≥q(L)]]` | 都不偏离（公式内容逐字一致） | 见 #1 式号纠正 |
| 4 | 变换式标签 `y_i^trans(t)=Pr[q(S)>q(L)−t]` | 都不偏离（公式内容逐字一致） | 见 #1 式号纠正 |
| 5 | t* 网格搜索（spread 目标）= 式(3) | 都不偏离（式号正确） | 与论文式(3)逐字一致 |
| 6 | BCE 训练 = 式(4) | 都不偏离（式子内容一致，定位略宽） | 论文式(1)/(2)/(4) 均为 BCE，仅标签不同；REVIEW 只标式(4)略窄 |
| 7 | 路由 `score>τ→small`（§4.5） | 都不偏离 | 与论文逐字一致 |
| 8 | cost advantage=路由到小模型占比（§2.3） | 都不偏离 | 与论文逐字一致 |
| 9 | 降级项 DeBERTa-v3-large→哈希 n-gram 特征；BART→词法代理；MixInstruct→合成数据 | 都不偏离（论文未规定离线替身=实现选择，fidelity 边界已标注） | 诚实降级、无伪造 |
| 10 | gap1：概率标签在默认合成路径退化为确定标签 | 都不偏离（机制已实现，默认数据未触发=覆盖缺口） | 非代码偏离论文 |
| 11 | gap2：式(3)/(4) 变换标签链路无端到端 demo/测试 | 论文未规定（实现选择/覆盖缺口） | 非论文偏离 |
| 12 | gap3：全批量 GD（lr=0.5, epochs=300） | 论文未规定（实现选择） | 论文未指定优化器构型 |
| 13 | gap4：cost advantage 无量纲占比 | 都不偏离（与论文 §2.3 一致） | REVIEW 判定正确 |

## 逐项展开

### 1—4. 三种训练标签的「式号归属」与公式内容（REVIEW 符合项表第 1–4 行）

**问题**：REVIEW 符合项表把三种标签分别标为「式(1) 确定标签」「式(2) 概率标签样本均值」
「式(3) `y^trans(t)=…`」，并把「式(3) t* 网格搜索」与「式(4) BCE 训练」另列。经回 `raw/hybrid-llm.html`
核对，**论文里三种标签公式本身均无式号**（行内公式），编号 (1)–(4) 属于损失/网格搜索目标式。

**论文原文**（`raw/hybrid-llm.html`）：
- 确定标签（§3.1 行内，`id="S3.SS1.p1.m1"`，无式号）：
  > `y_i^det = 𝟙[q(S(x_i)) ≥ q(L(x_i))], i=1,…,N` — "We assign boolean labels … to each training query with the BART score as the quality function q(·)."
- 式(1)（`id="S3.E1"`，display 式）：
  > `L(w) = −(1/N) Σ_{i=1}^N [ y_i^det log p_w(x_i) + (1−y_i^det) log(1−p_w(x_i)) ]`
- 概率标签（§3.2 行内，无式号）：`y_i^prob := Pr[H(x_i)≥0] = E[𝟙[q(S(x_i))≥q(L(x_i))]]`；
  式(2)（`id="S3.E2"`）为同型 BCE（仅标签换成 `y_i^prob`）。
- 变换标签（§3.3 行内，`id="S3.SS3.p2.m1"`，无式号）：
  > `y_i^trans(t) := Pr[H(x_i)≥−t] = Pr[q(S(x_i)) > q(L(x_i)) − t]`
- 式(3)（`id="S3.E3"`）= **t* 网格搜索目标**：`t* = argmax_t (1/N²) Σ_{(i,i')} |y_i^trans(t) − y_i'^trans(t)|`；
  式(4)（`id="S3.E4"`）= 用 `y_i^trans(t*)` 的 BCE。

**文档**：`architectures/hybrid-llm/REVIEW.md:15-19`（把确定/概率/变换标签分别写为「式(1)/(2)/(3)」，
`REVIEW.md:18` 又同时把「式(3) t* 网格搜索」与「式(3) 变换标签」并列，自相矛盾）。
对照：`architectures/hybrid-llm/plan.md:32-34` 与 `notes/2404.14618-Hybrid-LLM.md:10-12`
**正确**地把三种标签写作「式(n) 前，无号」，并把式(1)/(2)/(3)/(4) 归于 BCE/网格搜索目标——
即 REVIEW 的式号标注与 plan/notes 不一致、与论文不符。

**代码**：`implementations/hybrid-llm/hybrid_llm/labels.py:6-14`（模块 docstring）同样把
`y_i^det/y_i^prob/y_i^trans(t)` 分别冠以「(Eq. 1)/(Eq. 2)/(Eq. 3)」，并在第 10–14 行又把
「threshold selection」写作「(Eq. 3 objective)」——即**代码注释里的式号归属也错**（第 13 行的
"Eq. 3 objective" 单独看是对的）。函数体本身（`labels.py:41-48`、`71-76`、`79-87`）公式内容正确。

**结论 / 归类**：
- **公式内容**：三标签 + t* 目标**逐字忠实论文**（含关键细节：确定/概率用 `≥`，变换用严格 `>`，
  且 t>0），归 **都不偏离**。
- **式号归属**：REVIEW.md 与 `labels.py` docstring 都把三种**无号行内标签**误标成「式(1)/(2)/(3)」，
  与论文不符 → **文档偏离论文（式号指认）+ 代码注释偏离论文（式号）**。这是引用精度问题，
  不影响算法正确性，但须在 REVIEW（历史）与代码 docstring 之外纠正。

### 5. t* 网格搜索（REVIEW「式(3) t* 网格搜索」）

**论文原文**：式(3)（`S3.E3`）`t* = argmax_t (1/N²) Σ_{(i,i')} |y_i^trans(t) − y_i'^trans(t)|`；
正文 "We currently solve the above optimization problem via grid-search"（§3.3）。

**代码**：`labels.py:90-100` `_mean_abs_pairwise_diff`（实现 `(1/N²) Σ_{i,j} |y_i−y_j|`）、
`labels.py:110-125` `select_transform_threshold`（网格搜索取 argmax）。

**结论**：**都不偏离**（式(3) 至此才被正确编号；REVIEW 这一行编号正确）。

### 6. BCE 训练（REVIEW「式(4) BCE 训练」→ `router.py:54 fit`）

**论文原文**：式(1)/(2)/(4) 三个损失均为 BCE，区别只在标签（`y^det`/`y^prob`/`y^trans(t*)`）。

**代码**：`router.py:54-88` `LogisticRouter.fit` 用全批量 BCE 梯度下降（`router.py:79` `err=sigmoid(z)−y`）。

**结论**：**都不偏离**（BCE 机制一致）。唯 REVIEW 只标「式(4)」略窄——BCE 损失在论文为
式(1)/(2)/(4) 三条，REVIEW 仅提式(4)；属表述精度问题，不影响结论。

### 7. 路由规则 `score > τ → small`（§4.5）

**论文原文**（§4.5）："All queries with router score higher than the threshold will be routed
to the small model."

**文档**：`plan.md:25-28`、`views.md`（threshold τ 旋钮）。

**代码**：`routing.py:20-36` `route`（`routed_to_small = score > threshold`，第 30 行）。

**结论**：**都不偏离**（严格 `>`，与论文一致）。

### 8. cost advantage = 路由到小模型占比（§2.3）

**论文原文**（§2.3）："we define cost advantage as the percentage of queries routed to the smaller model."

**代码**：`routing.py:108` `cost_advantage = n_small / n`；`routing.py:69-74` 注释同步声明其为
"the paper's dimensionless cost (§2.3)"。

**结论**：**都不偏离**。REVIEW 判定正确（`REVIEW.md:21`）。

### 9. 降级项三件套（DeBERTa / BART / MixInstruct → 离线替身）

**论文原文**：§4.1 "We use DeBERTa-v3-large (300M) as the backbone"；§2.3 "we use the BART score …
to evaluate response quality"；§4.1 "We use the MixInstruct dataset"。

**代码**（`file:line`）：
- `features.py:16` `FeatureExtractor` 接口 / `features.py:26` `HashingNgramFeatures`（字符 n-gram 哈希）；
- `quality.py:16` `QualityScorer` 接口 / `quality.py:45` `SyntheticQualityScorer`（char/token Jaccard 词法代理）；
- `synthetic.py:74` `make_synthetic_data`（难度相关响应破坏）。

**结论**：**都不偏离**（论文未规定离线替身，属**实现选择**；三处均以可注入接口显式降级、
README 已诚实标注，无伪造）。REVIEW 判定正确。

### 10. gap1：概率标签在默认合成路径退化为确定标签

**事实核查**：`SyntheticQualityScorer.quality`（`quality.py:70-80`）确为确定性函数；默认
`make_synthetic_data` 每条查询只给 1 条响应，故 `probabilistic_labels`（`labels.py:51-76`）
在默认路径下退化为 `deterministic_labels`；多采样语义仅由 `_as_sample_lists`（`labels.py:24-38`）
的嵌套序列 API 支持、未被默认数据实际触发。

**结论**：**都不偏离**。论文 §3.2 的概率标签机制已在代码中实现（`labels.py:71`），只是默认合成
数据没有随机采样故未触发——这是**测试覆盖缺口**，不是代码偏离论文；REVIEW 原文亦如此定性
（「分支缺少端到端测试覆盖」）。

### 11. gap2：变换标签链路无端到端 demo/测试

**结论**：**论文未规定（实现选择）**。`select_transform_threshold`（`labels.py:110`）与
`transformed_labels`（`labels.py:79`）已实现并有单测（`tests/test_labels.py`），仅 README 主 demo
未走「transformed→t*→fit」链路；属覆盖缺口，与论文内容无冲突。

### 12. gap3：全批量 GD（lr=0.5, epochs=300）

**论文原文**：§4.1 仅 "We train each router with the corresponding loss from Section 3 for [epochs]"，
未指定优化器/学习率（正文可见处无 Adam/SGD 声明）。

**代码**：`router.py:54-60` `fit(lr=0.5, epochs=300)`、全批量梯度下降（`router.py:74-85`）。

**结论**：**论文未规定（实现选择）**。REVIEW「论文未指定优化器，属实现选择」判定正确。

### 13. gap4：cost advantage 无量纲占比

**结论**：**都不偏离**。论文 §2.3 明言绝对成本可含 latency/FLOPs/能耗但在本作中弃用、
改用「路由占比」作统一代理；`models.py:27-28` `cost_per_token`/`seconds_per_step` 仅报告、
不进决策（`models.py:18-23`），与论文口径一致。REVIEW 判定正确。

---

**终核总结**：Hybrid-LLM 实现与文档的**算法实质**（三标签、t* 网格搜索、BCE、阈值路由、
cost advantage 口径）全部忠实论文；唯一需要纠正的是 **REVIEW.md 与 `labels.py` docstring 对三种
训练标签的式号归属错误**（标签本身无式号；式(1)/(2)/(4)=BCE、式(3)=t* 式）。其余均为已声明的
离线替身降级或测试覆盖缺口，非偏离论文。