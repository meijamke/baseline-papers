# Structure-Aware-Uncertainty 终核 VERIFY.md（以论文原文为唯一事实）

> 终核工单 #96 组④。本文件**以论文原文为唯一事实**，逐项复核上一轮 `REVIEW.md` 的审视结论。
> 论文事实来源 = `raw/2612.22031-Structure-Aware-Uncertainty.txt`（全文 dump，本终核逐字核实；该 dump 在 read-papers 步骤已下载，但**未随本仓库 `raw/` 提交**，仅 `raw/2611.05394-Feasibility-Condition.txt` 在库）＋ `notes/2612.22031-Structure-Aware-Uncertainty.md` 逐字引文交叉核实。凡论文原文可逐字回溯的结论，给 §/式号 + 逐字引文。
> 只写本 `VERIFY.md`；不改 `REVIEW.md`/`plan.md`/`views.md`/`code-4plus1.md`/实现代码/共享汇总（文件隔离）。

## 一、汇总表

| # | 争议点（REVIEW 原结论） | REVIEW 原判定 | 终核归类 | 结论 |
|---|---|---|---|---|
| S1 | 式(1) 逐 token Shannon 熵（全词表、自然对数） | ✅ 一致 | 都不偏离 | 符合（逐字在） |
| S2 | 式(2) 行级 upper-quantile（Line Mean/P50/P75/P90/P95/Max） | ✅ 一致 | 都不偏离 | 符合（逐字在） |
| S3 | 式(3) AST (type × depth × reverse depth)，rdepth=depth_max−depth | ✅ 一致 | 都不偏离 | 符合（逐字在） |
| S4 | Table I 11 类语句 + depth/rdepth 分箱 0..4+ | ✅ 一致 | 都不偏离 | 符合（逐字在） |
| S5 | 29 特征 = 8 全局 + 9 cell 分位 + 12 轴向 | ✅ 一致 | 都不偏离 | 符合（§IV-C 逐字在） |
| S6 | per-model LR + RF 取平均（Combined，0.5×LR+0.5×RF） | ✅ 一致 | 都不偏离（结构）/ 代码偏离（sklearn→stdlib，已声明） | 符合 |
| S7 | 无监督分位数对齐（RQ4，10 条无标签） | ✅ 一致 | 都不偏离 | 符合（逐字在） |
| S8 | 风险阈值 10%/25%/50% 分位路由 | ✅ 一致 | 都不偏离 | 符合（50% 确在论文） |
| S9 | cost = cloud API calls + tokens（算力口径、非货币） | ✅ 一致 | 都不偏离 | 符合（逐字在） |
| S10 | 延迟 (C) 缺失·未定义 | ✅ 一致（如实反映） | 都不偏离 | 符合（全文 0 命中） |
| S11 | 云端 LLM = GLM-5.3 | ✅ 一致 | 都不偏离 | 符合（逐字在） |
| D1 | 4open.science 复现包未能接入 | 未接入（如实） | 都不偏离 | 属实（README §〇 记录 401） |
| D2 | 真实 LLM 全词表概率 → 合成注入 | 降级 | 论文未规定=实现选择（离线替身，README §七声明） | 属实 |
| D3 | 7 LLM × 3 benchmark × 16,735 → 合成模板 | 降级 | 论文未规定=实现选择（离线替身，README §七声明） | 属实 |
| D4 | sklearn LR/RF → stdlib 重写 | 降级 | 代码偏离论文（论文点名 scikit-learn）· 已声明 | 属实，非伪造 |
| D5 | GLM-5.3 未接真机（仅 endpoint="cloud" 标记） | 降级 | 论文未规定=实现选择（离线替身，README §七声明） | 属实 |
| D6 | comment 深度启发式「最近前驱语句深度」 | 降级 | 论文未规定=实现选择 | 属实 |
| G1–G5 | 合成信号/RF-LR 简化/对齐仅合成验证/comment 启发式/口径未闭环 | gap | 论文未规定=实现选择（READC §七已声明） | 属实 |

## 二、逐项展开

### S1 式(1) 逐 token Shannon 熵

**论文原文**：§II-A（式(1)）*"the full-vocabulary Shannon entropy of p_t … under the natural logarithm"*（`raw/2612.22031` 逐字）。
**代码**：`entropy.py:15-32` `shannon_entropy` 用 `math.log`（自然对数）、先归一化再 `−Σ q·ln q`。
**结论**：**都不偏离**（全词表、自然对数、逐 token 均一致）。

### S2 式(2) 行级 upper-quantile 聚合

**论文原文**：§II-B（式(2)）*"metric ∈ {Line Mean, Line Median(P50), Line P75, Line P90, Line P95, Line Max}"*。
**代码**：`structure.py:174-183` `_line_metrics` 六度量；`structure.py:39-44` `LineRecord` 六个字段。
**结论**：**都不偏离**（六度量名与集合逐字对应）。

### S3 式(3) AST 结构维度

**论文原文**：§II-C（式(3)）*"rdepth_ℓ = depth_max − depth_ℓ"*（`raw/2612.22031` 逐字，式号 (3)）。
**代码**：`structure.py:215` `reverse_depth=depth_max − depth`；`structure.py:55-57` `cell_key=(type, depth_bin, reverse_depth_bin)`。
**结论**：**都不偏离**。

### S4 Table I 11 类语句 + 分箱

**论文原文**：Table I（§II-C）语句类型 Comment/Documentation/Assignment/Conditional/Invocation/Iteration/Flow Transfer/Import/Definition/Exception/Context Management + Other；*"the 11 specific types cover 99.88% of all non-blank lines"*；depth *"grouped into five bins (0,1,2,3, and 4+)"*。
**代码**：`taxonomy.py:18-31` `STATEMENT_TYPES`（11 类 + other）；`taxonomy.py:34` `MAX_DEPTH_BIN=4`；`taxonomy.py:37-40` `depth_bin`。
**结论**：**都不偏离**（11 类名与 AST 节点映射逐字对应）。

### S5 29 特征 = 8 + 9 + 12

**论文原文**：§IV-C 逐字 *"Global metrics (8 features): … mean, standard deviation, minimum, median, the fractions of tokens with uncertainty above 1 and above 2, token count, and log token count"*；*"Cell percentile summaries (9 features): … top-1/3/5/10 means, overall mean, P75, P90, the share of cells at or above the 90th percentile, and the log count of cells present"*；*"Axis-wise (12 features): 2 quantiles × 3 axes × 2 summaries"*。
**代码**：`features.py:36-51` `global_features`（8）、`features.py:107-126` `cell_features`（9）、`features.py:129-155` `axis_features`（12）、`features.py:158-174` `FEATURE_NAMES`、`features.py:177-183` `compute`。
**结论**：**都不偏离**（8/9/12 的每一项与论文逐字对应，非实现自造）。

### S6 per-model LR+RF 取平均（Combined）

**论文原文**：§IV-C 逐字 *"averages a regularized Logistic Regression (Logistic) classifier and a Random Forest (RF) classifier (risk = 0.5×Logistic + 0.5×RF, implemented in scikit-learn)"*，均值 ROC-AUC 0.7065。
**代码**：`predict.py:259` `CombinedRisk` 平均 `LogisticRisk`+`RandomForestRisk`（`predict.py:263-283` 逐模型求和再除 k，即 0.5×LR+0.5×RF）。
**结论**：**都不偏离**（结构上「0.5×LR+0.5×RF」逐字保留）；但论文点名 **implemented in scikit-learn**，代码用 stdlib 重写（`predict.py:59` GD、`predict.py:122` Gini CART）——这是**代码偏离论文**（工具层），README §七已诚实声明「不声称与 sklearn 逐位一致」，非伪造。

### S7 无监督分位数对齐（RQ4）

**论文原文**：§IV-D2 逐字 *"We randomly sample 10 unlabeled cases for alignment and 100 disjoint cases for evaluation"*。
**代码**：`align.py:48-53` `Alignment.align`：`q=ecdf(agent_ref,x[j])` → `quantile(func_ref[j], q)`。
**结论**：**都不偏离**（分位数映射 + 无标签样本逐字对应）。

### S8 风险阈值 10%/25%/50%

**论文原文**：§IV-D3 *"Routing only the riskiest 10% or 25% of edits …"*；Table XII 明确列出 *"10%, 25%, and 50% routing thresholds"*；§IV-D3 逐字 *"Raising the threshold to 50% nearly doubles cloud calls (from 5.44% to 10.61%), while Gap Recovery rises only to 13.3%"*。
**代码**：`align.py:67-75` `select_threshold`：`quantile(risks, 1−fraction)`；`router.py:44-48` `risk > threshold → cloud`；`offline.py:88-91` 三档 0.10/0.25/0.50。
**结论**：**都不偏离**（10%/25%/50% 三档阈值均在论文正文有据）。

### S9 cost = cloud API calls + tokens（非货币）

**论文原文**：§IV-D2 逐字 *"Across both benchmarks, we measure cloud cost by the number of API calls and tokens."*；*"Gap Recovery =(Routed−Local)/(Cloud−Local)"*；完整质量定义 §III-B *"A generated program is labeled correct if it passes every test case and incorrect if any assertion, runtime exception, or timeout occurs."*。
**代码**：`router.py:54-58` `cloud_call_share`、`offline.py:82-86` `token_share`，全包无 `$`/货币单位。
**结论**：**都不偏离**（成本=cloud calls+tokens 算力口径、非货币，逐字对应）。

### S10 延迟 (C) 缺失

**论文原文**：全文 grep `latency|delay|RTT|wall-clock|response time|overhead` **0 命中**（仅 §VI 有 "over half of the decoding steps" 的 "half"，非延迟）。
**代码**：全包无 latency 字段/轴（README §三/§四「延迟缺轴，bench 端需外部补测」）。
**结论**：**都不偏离**（如实反映「延迟未定义」）。

### S11 GLM-5.3 云端 LLM

**论文原文**：§IV-D2 逐字 *"We select GLM-5.3 [42] as the cloud LLM"*；§IV-D2 逐字 *"pair both Qwen 3.8 27B and Ornith 1.5 35B A3B with GLM-5.3"*。
**代码**：`router.py:19` `CLOUD="cloud"`，README §七声明「不接真机」。
**结论**：**都不偏离**（GLM-5.3 确为论文云端 LLM，非 plan/notes 外插）。

### D1–D6 降级项（fidelity 边界，README §七逐项声明）

- **D1** 4open.science 复现包：论文正文给出匿名仓库，README §〇真实验证到 `401 {"error":"not_connected"}`（`README.md:13-32`）——**都不偏离**（如实记录，非缘造「无包」）。
- **D2** 真实 LLM 概率 → 合成注入：`synthetic.py:47` `ScoredProgram.line_entropies` 由调用方注入——**论文未规定=实现选择**（离线替身，README §七声明）。
- **D3** 7 LLM × 3 benchmark × 16,735 → 6 函数 + 4 patch 模板确定性合成：`synthetic.py:64/181` 模板、`synthetic.py:277/285/293` 生成——**论文未规定=实现选择**（论文 §II 的 7×3×16,735 是实验规模，非离线实现的强制要求）。
- **D4** sklearn → stdlib 重写：见 S6，**代码偏离论文（已声明）**。
- **D5** GLM-5.3 未接真机：`router.py:18-19` 仅 `LOCAL="local"`/`CLOUD="cloud"` 标记——**论文未规定=实现选择**（离线替身）。
- **D6** comment 深度启发式：`structure.py:109-122/160-162` 取「最近前驱语句深度」——**论文未规定=实现选择**（论文 Table I 只把 comment 经 tokenize 识别，未定义 comment 的 depth；§II-C 明言「Python's AST omits comments」，故深度无定义，实现自选）。

### G1–G5 gap（与 D 项一一对应，README §七均已声明）

- **G1** 合成训练信号：`synthetic.py:227-245` 按 statement type 基线 + bug 行 `RISK_SPIKE=1.30` 注入——**论文未规定=实现选择**，预测器结构与论文一致、数值不可比（README §七声明）。
- **G2** 对齐仅合成验证：`make_agent_patches` 用 `scale=0.55, offset=-0.12`（`synthetic.py:289`）人为制造漂移——**论文未规定=实现选择**（论文用 10 条真实无标签 patch，§IV-D2 有据；离线用合成替身）。
- **G3** RF/LR 简化重写：`predict.py:75-85` 全批量 GD、`predict.py:154-242` Gini CART，超参 `lr=0.3/epochs=300`、`n_trees=25` 非论文指定——**论文未规定=实现选择** + **代码偏离论文（工具层，已声明）**。
- **G4** comment 深度启发式：同 D6。
- **G5** 成本/质量未闭环到 benchmark：demo 只报 call share/token share/precision/recall（`offline.py:76-91`），Gap Recovery 三档 Pass Rate 需真实隐藏测试回填——**论文未规定=实现选择**（README §三/§四声明）。

## 三、终核总评

Structure-Aware-Uncertainty 的 REVIEW 结论**整体忠实，无编造**：式(1)(2)(3)、Table I 11 类、29 特征 8+9+12 分解、LR+RF Combined（0.5×LR+0.5×RF）、无监督对齐（10 无标签）、10%/25%/50% 三档阈值、GLM-5.3、成本「API calls + tokens」非货币、延迟 0 命中——全部能在论文 raw dump 逐字溯源（§II-A/B/C、§III-B、§IV-C、§IV-D2/§IV-D3）。

**两点如实补充**：
1. **29 特征分解 8/9/12 逐字在论文 §IV-C**（非实现自造），REVIEW 引用成立；其中 cell/轴向的「mean/max」压缩表述，实现按论文 §IV-C 原文的忠实解读实现，README §七已声明这一解读，属**论文未规定=实现选择**范畴（轴向「mean over categories of within-category mean / max」的具体聚合次序论文未逐字展开）。
2. **sklearn→stdlib 是唯一「代码偏离论文」点**：论文 §IV-C 明言 *"implemented in scikit-learn"*，代码用 stdlib 重写（`predict.py:59/122`）；README §七已诚实声明并定位为「结构复现 + 合成降级，非复现包对接」，不声称与 sklearn 逐位一致，非伪造。

其余降级项（D1–D6）与 gap（G1–G5）均为「论文未规定=实现选择」的显式离线替身，REVIEW 与 README §七 已逐项声明，结论成立。**本组无「文档偏离论文」、无隐藏「代码偏离论文」。**