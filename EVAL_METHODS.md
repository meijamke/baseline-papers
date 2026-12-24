# EVAL_METHODS.md — 12 篇模型路由论文的评测方法对照

> 目的：逐篇核清「论文里到底是怎么做评测的」，作为后续（实现 → 评测 → 帕累托前沿）的对照地基。
> 口径：**回论文原文**核。`raw/` 里有的用 raw（hybrid-llm、self-ref、hera、pace、feasibility-condition），没有的从 arXiv 原文取（abs/html 全文：babr、pro-router、consroute、rsi-router、delegent、structure-aware-uncertainty、hybridinfer）。找不到的一律标「原文无法确认」，不编数。
> 每篇固定八项：① 评测数据集/任务+规模 ② 涉及模型 ③ 对比基线/对照 ④ 指标（quality/cost/latency 各自口径）⑤ 评测协议 ⑥ 主要结果数字 ⑦ 证据（章节/表号 + 逐字英文引文）⑧ 是否与别篇共用同一评测基准。最后给横向小结。
> 成本口径与延迟三选一，沿用仓库红线口径（见 `AGENTS.md`：成本判明是否含延迟；延迟=独立轴/并入成本/缺失）。

---

## 1. Hybrid LLM（arXiv 2404.14618）

- **评测数据集/任务 + 规模**：`MixInstruct`（Jiang et al., 2023），由 4 个公开指令数据集拼成（Appendix B / Table 5）：Alpace-GPT4 4,179 + Dolly-15K 1,381 + GPT4All-LAION 13,547 + ShareGPT 567 = **20K** 指令样本；任务跨问答/摘要/信息抽取。训练集 = 从 MixInstruct **均匀抽 10K** 条，每条对每模型 **生成 10 个响应**；验证/测试切分与 MixInstruct 相同。
- **涉及模型**：小模型 = FLAN-t5 (800m)、Llama-2 (7b)、Llama-2 (13b)、FLAN-t5 (11b)；大模型 = Llama-2 (13b)、GPT-3.5-turbo、FLAN-t5 (11b)。router 本体 = DeBERTa-v3-large（**300M**）。
- **对比基线**：**all-at-large**（全走大模型）、**all-at-small**（全走小模型）、**random**（[0,1] 随机数低于阈值走大模型）。明确说明此前无人做 LLM 间路由，无更强基线对照。
- **指标**：
  - quality = **BART score**（仍另用 GPT-4 评分做 §4.6 交叉校验）。
  - cost = **cost advantage = 路由到小模型的查询占比**（无量纲代理；绝对成本被明言弃用）。
  - latency = 仅 §4.4 测 router 自身开销（Table 2），**非路由权衡轴**。
- **评测协议**：三种 router（deterministic / 概率软标签 / 数据变换软标签 t*，§3.1–3.3）；§4.5 用 **calibration set 选路由阈值**并验证其在 test 上泛化；§4.7 测跨模型对泛化（pearson/spearman 相关）。10 个响应/查询以覆盖 LLM 抽样随机性；latency 在 200 条查询上平均。
- **主要结果**：**最多省 40% 大模型调用、质量不降**（摘要："up to 40% fewer calls to the large model, with no drop in response quality"）。
- **证据**：§4.2 Router Performance Results（图 5/Table 1）；§4.4/Table 2；Appendix B/Table 5。原文："We uniformly sample 10k training examples… for each of which we generate 10 responses from all LLMs"; "We use BART score as the quality metric and use fraction of queries routed to the small model (cost advantage) as the efficiency metric"。
- **是否与别篇共用基准**：自用 MixInstruct（20K 指令），**不与别篇共用**；但模型对含 Llama/FLAN-t5，与 self-ref 模型族不同、与 hera 的 Hybrid LLM 基线同名。

## 2. Self-REF（arXiv 2410.13284）

- **评测数据集/任务 + 规模**：4 个公开数据集——**MMLU**（57 科多选，正文用 val set）、**OpenBookQA**（5,957 多选）、**GSM8K**（1,331 test set）、**MedQA**（12,723 医学多选）。路由 + 拒答（rejection）两任务。
- **涉及模型**：本地可微调小 LLM = **Llama3-8B-Instruct、Mistral-7B-v0.3-Instruct**；云上大 LLM = **Llama3-70B-Instruct**（仅用 in-context，不再微调）。
- **对比基线**（4 个置信度基线）：Verbalizing Uncertainty、Verbalizing Yes/No Tokens、Zero-shot Logits、Fine-tuned Logits。
- **指标**：
  - quality = **accuracy**（与 Llama3-70B 持平 parity）；拒答用 **ROC（TPR vs FPR）**；校准用 **ECE / Brier Score / Cross-entropy**（RQ3）。
  - cost = **GPU hours + latency**（§6，复合、含延迟）。
  - latency = 并入成本（B）；另有 Table 1 报 **per-token latency (sec)** 与 speed-up（2.03×、2.00×），但非独立帕累托轴。
- **评测协议**：LoRA（rank 2/4/8）、batch 4、lr 1e-4、≤8 epochs、其余超参按验证集 perplexity grid search（Appendix B/C）；推理解码 temperature=0、top-p=1.0、贪心、**固定 seed=2024**；§5.2 选「达成 70B parity 的**最小 routing rate**」为工作点；§5.4 消融 gradient masking（OpenBookQA）；§5.5 跨数据集迁移（OpenBookQA→MMLU）。
- **主要结果**：Llama3-8B 在 MMLU 上**仅路由 39% 查询**即达 70B parity（OpenBookQA/GSM8K/MedQA 为 49%/65%/40%）；Mistral-7B 为 70%/50%/75%/70%。
- **证据**：§4.1–4.2、§5.1–5.5；Table 1/2、Figure 2/3/4/5；Appendix B/C。原文："confidence-based routing of just 39% of queries can achieve comparable performance to routing to the Llama3-70B-Instruct model alone"; §6 "we measure cost primarily in terms of GPU hours and latency"。
- **是否与别篇共用基准**：**共用 MMLU / GSM8K**（与 babr 的 MMLU、consroute/pro-router 的 MMLU+GSM8K 同源，但各家取样/口径不同）。

## 3. Hera（arXiv 2605.24598）

- **评测数据集/任务 + 规模**：3 个长程 agent 基准——**ALFWorld**（3,827 任务、6 类居家活动）、**WebShop**（>1.1M 商品、12k 用户指令）、**AppWorld**（9 个 app、457 API、750 编码类任务）。episode 上限：ALFWorld 50 步 / WebShop 20 步 / AppWorld 50 步。
- **涉及模型**：device = **Qwen2.5-7B-Instruct**（MNN 引擎、RTX 4090、BF16）；cloud = 闭源 **Qwen-Max**（官方 API）。router = Qwen2.5-0.5B backbone 换成二分类头，**494M**，冻结主干只训末两层 attention+头（30M）。泛化对：Llama 3.1 8B Instruct / GPT-5.4（Appendix C.3）。
- **对比基线**：**device-only、cloud-only**、随机 step 路由（按预设概率）、以及 **Eagle、FrugalGPT、Hybrid LLM、RouteLLM**（请求级路由，逐 step 应用）。
- **指标**：
  - quality = **task success rate（%）**。
  - cost = **云 API 费用（10⁻³ $）+ 云调用次数**（§6.2 说 "cost includes closed-source cloud API fees and end-to-end latency"——与 Table 1 分列 Cost/Time **存在措辞冲突，标注存疑**）。
  - latency = **端到端轨迹时延（秒，墙钟）**，仅测量报告、**不进 RL 奖励/目标**。
- **评测协议**：两阶段训练（IL 冷启动 30 iter、cost-aware RL 50 iter，实际最优 ~10 IL + 15 RL）；AdamW，IL lr 4e-5 / RL lr 1e-5，batch 64(IL)/256(RL)，N=8、δ=0.5、γ=1.3、**ε=0.05、β=0.1**（Table 4 敏感性）；2×H100 训练；**3 runs 平均**。
- **主要结果**：达成 **92.5% cloud-only 成功率**，仅用 **46.3% 的 step**/53.6% 云成本/69.3% 端到端时延（平均）；单个 device/cloud 成功率 ALFWorld 48.6%/90.9%、WebShop 3.8%/35.6%。
- **证据**：§6.1 Benchmarks/Baselines、§6.2 Overall Results/Table 1、Appendix C.2/C.3（Table 3/4）。原文："achieving 92.5% of the cloud-only success rate with cloud use in only 46.3% of steps"。
- **是否与别篇共用基准**：**共用 ALFWorld / WebShop**（与 rsi-router 的这两基准同源；模型对同为 Qwen 家族但规模/云模型不同）。

## 4. BABR（arXiv 2612.02027）

- **评测数据集/任务 + 规模**：**MMLU**（13,936 去重题）与 **HotpotQA**（从 training split 均匀抽 14,000 例）。判定：MMLU = 选项字母 exact-match；HotpotQA = 官方归一化 exact-match。
- **涉及模型**：固定链 **Llama-3.2-3B → Qwen3-14B → Llama-3.3-70B → GPT-5.4**（skip-DAG 加全部后继边）；本地模型 4-bit 量化在 4×A10 GPU，成本记 aggregate GPU-hours；GPT-5.4 按 $2.50/$15.00 per M token 折算（r_A10=$0.203/A10 GPU-hour）。
- **对比基线**：简单基线（multistage confidence cascade、post-hoc deferral、**Always-GPT**）；固定链配 **AutoMix、Cascaded Human–AI(CHA)、FrugalGPT、Reliable ECE**；skip-DAG 配 AutoMix + 单次路由 **RouterDC、GraphRouter、RouteLLM**。
- **指标**：
  - quality = **correctness（二值）**，约束口径 = **selective risk（自动化答案条件错误率 ≤α）** + **automation coverage（≥κ）**。
  - cost = **trajectory cost（A10 等值 GPU-seconds）**，含人工 deferral 成本 h。
  - latency = **未定义**（仅 intro 一句 "differ markedly in capability, latency, and cost"）。
- **评测协议**：**20 seeds**，每 seed 随机分 3,000/3,000 → D_fit/D_opt、6,000 → D_cert、余 → D_test（|D_test|=1,936 MMLU / 2,000 HotpotQA）；扫 8 个 α、κ∈{30,50,70}%、8 个人工成本乘数 → 192 工作点 ≈3,840 grid cells；δ=0.10、(λ,ρ)=(2,0.2)；commit 风险估计 = L2 正则 logistic 回归 + 续接值 = 标准化 Ridge 回归；单边 Clopper–Pearson 认证；显著性用 exact two-sided sign-flip 检验（seed 为推断单位）。
- **主要结果**：配对轨迹成本 **降 7.7%–78.6%**；MMLU skip-DAG 比 AutoMix/RouterDC/RouteLLM/最优路径 **便宜 18.2%–33.3%**，固定链比 CHA/AutoMix/ECE 便宜 7.7%–33.8%；HotpotQA 降 **35.7%–78.6%**（认证率 24.7%）。单模型 MMLU/HotpotQA：Llama-3.2-3B 62.27/62.24，Qwen3-14B 77.60/73.99，Llama-3.3-70B 81.94/76.29，GPT-5.4 92.87/82.76（Table S1）。
- **证据**：§3–4（Theorem 3 单次认证）、"Baselines and Evaluation Protocol"、"Ablation study"；Supplementary S2.5/S3/S4。原文："MMLU uses 13,936 deduplicated questions; for HotpotQA, we uniformly sample 14,000 unfiltered examples"; Table S1/S2。
- **是否与别篇共用基准**：**共用 MMLU**（与 self-ref / consroute / pro-router 同源）；HotpotQA 为本批 12 篇内独用。

## 5. Pro-Router（arXiv 2608.28726）

- **评测数据集/任务 + 规模**：**15 个 benchmark**（多模态）——9 单图（C18[ChartQA/DocVQA/MathVista/MMBench/MMMU 分层混合]、A-OKVQA、MathVerse、MMStar、HallusionBench、RealWorldQA、OCRBench、MM-Vet、MathVision）+ 2 多图（MileBench、MuirBench）+ 4 文本（**MMLU、GSM8K、CoQA、TriviaQA**）。test split **106–682 条**；答案由强 LLM-judge 判语义等价、不确定判错。
- **涉及模型**：小模型（edge，g5.12=4×A10G）= **Qwen2.5-VL-7B、LLaVA-OneVision-7B、Pixtral-12B**；大模型（cloud，p4d=8×A100）= **Qwen2.5-VL-72B**。verifier = ~67k CPU 轻头；pre-scorer = TF-IDF+图像数+长度 logistic 回归。
- **对比基线**（4）：**RouteLLM**（278M query-only router）、**FrugalGPT**（DistilBERT-66M scorer）、**P(True)**、**AutoMix**（8 次 self-verifier）。
- **指标**：
  - quality = **AUROC、AUARC**（correctness 标签 shipping accuracy 面积）、**AUACC**（pairwise win/tie 标签）、**PGR = (acc_pipeline−acc_small)/(acc_large−acc_small)**。
  - cost = **论文未定义货币成本**；「accuracy-cost frontier」实为 PGR。
  - latency = 四类：verifier 信号时延（**2–3ms** vs scorer 47–119ms）、serving 时延(ms)、端到端吞吐(**req/s**)、网络 RTT 0/200/1000ms 鲁棒性。
- **评测协议**：单一 pooled verifier 在 15 基准上训练；阈值 τ 按 selective-prediction coverage 规则在 validation split **固定 ship fraction q 后校准**；消融（Table 2）比对 verifier 输入（per-token 分布 vs hidden 3584 维）、架构（2 层 transformer vs MLP）、管线优化（批调度、KV 准入门控）。
- **主要结果**：verifier 信号**比最便宜基线快 19–28×**、路由精度最高；端到端吞吐**比现有管线高 75%+**、是强基线的 **1.16–1.28×**（至 2.57×）；200/1000ms RTT 下保留 **90–95% / 90–96%** 吞吐；最大部署（M=3,N=4）达单云设备 **5.8–6.9×**。
- **证据**：§5（Datasets/Baselines/Metrics）、§6（Figure 4/5/6/7、Table 1/2）。原文："The nine single-image benchmarks are … the four text benchmarks are MMLU, GSM8K, CoQA, and TriviaQA"; "test splits range from 106 to 682 records"。
- **是否与别篇共用基准**：**共用 MMLU / GSM8K**（文本子集与 self-ref/consroute/babr 交集）；其余 13 个多模态基准本批独用。

## 6. ConsRoute（arXiv 2603.21237）

- **评测数据集/任务 + 规模**：训练/一致性标签用 **RouterBench**（36.5K 查询、8 个中英 NLP 数据集）；主结果在 **MMLU、GSM8K、HumanEval、MT-Bench**（MT-Bench 用 GPT-4o judge）。
- **涉及模型**：DLM（device，i5-12500H + RTX 3050）= **Qwen3-1.7B**；ELM（edge，RTX A6000）= **Qwen3-14B**；CLM（cloud，2×A6000）= **Qwen3-32B**。跨厂商对照：LLaMA-3.2-3B / Qwen3-14B / **DeepSeek-V3**（API，MoE 按激活 37B 计成本）。监督信号 = **Qwen3-Reranker-4B** 相似度 + 增强（有参考答案=规则、无=DeepSeek-V3 judge）。
- **对比基线**：**LLM-only、DLM-only、Edge-only**；学习型 = **RouteLLM (BERT)、RouteLLM (SW ranking)、MixLLM**。
- **指标**：
  - quality = **Acc(π)**（平均正确率，有参考答案 exact match、否则 LLM judge 语义恰当性）。
  - cost = **Cost(π) = 激活参数 × 生成 token 数**（无货币成本）。
  - latency = **Latency(π) = 端到端（含计算 + 通信时延）**；归一化 device=(0,0)、cloud=(100,100)。三维齐全。
- **评测协议**：K-means 聚类（elbow 定 K）→ 每簇 (τ1,τ2) 用**贝叶斯优化**最大化 U=λ1·Acc−λ2·Latency−λ3·Cost；在线增量 BO（200 请求窗口）；网络仿真 good/bad（带宽/丢包/单向时延/DNS）；消融 label augmentation 与 dynamic threshold；权重敏感性（κ1=λ1/λ2、κ2=λ1/λ3）。
- **主要结果**：**≥95% cloud 性能**、只耗 cloud-only 的 **60%–65% 时延**、约 **70% cloud 成本**、端到端与时延/成本各**近 40% 削减**；route 延迟仅 DLM prefill + 5M MLP。
- **证据**：§V（Figure 6–13、Table III）、Algorithm 1/2。原文："RouterBench … 36.5K queries from 8 NLP datasets in both Chinese and English"; "Cost(π) … total number of activated model parameters multiplied by the number of generated tokens"。
- **是否与别篇共用基准**：**共用 MMLU / GSM8K**（与 self-ref/babr/pro-router 交集）；RouterBench 作训练源（与 rsi-router 的引用同源）。

## 7. PACE（arXiv 2609.10372）

- **评测数据集/任务 + 规模**：**自建 3 个 CarQA 基准**（生产对话语料扩展改写、GPT-4-class 生成 + 10% 人工抽检）——CarQA-3k（1,810 QA，905 种子+905 改写）、CarQA-Para、CarQA-Volatile（脚本化价格变更事件）+ 跨域 **DuReader-3k**（3,000 dev）。主评测 = **75,000 instrumented requests / 10 arms** 单次 campaign；辅助 6,000-request DuReader campaign。
- **涉及模型**：L2 = **DeepSeek chat 模型**（关 CoT、限 20 输出 token）；检索 = 1024 维 embedding（Qdrant 余弦）；L0 语义缓存（2,000 条目）；filler = **小型填充模型（正文未指定 backbone/规模）**。
- **对比基线**（5 系统）：**Pure LLM**（直接 DeepSeek，质量参考/时延上界）、**Standard RAG**、**GPTCache**（静态 0.95 阈值）、**PACE-static**（部署生产点）、**PACE-full**；消融 A1–A4（静态 vs 自适应阈值 / filler off-fixed-adaptive / volatility on-off / 去 L1）。FrugalGPT 式模型级联明确**只讨论不实测**（与异构答案源正交）。
- **指标**：
  - quality = **LLM-as-judge 答案质量**（固定 rubric、**300 条双盲人工校准**）+ **cache error rate** + **filler–answer conflict rate**。
  - cost = **token / dollar cost（per-request API token 计费）**，作为约束项；逐字无 latency 成分。
  - latency = **PTFR P50/P95/P99**、filler first-frame time、**PL P50/P95**、总完成时间（**独立主目标轴**）。
- **评测协议**：FastAPI 部署于机器人汽车销售服务；load sweep（并发变化）、非平稳 ramp 压力测试、volatility 评估（stale-answer rate）、gate 回放；预注册 protocol、seed 固定。
- **主要结果**：级联把纯 LLM 的 **P95 PTFR 减半（0.29 vs 0.53s，静态阈值）**；admission off 时 volatile 命中 **86.0% 陈旧**（命中率 96.6%），1h TTL 限制陈旧窗口。
- **证据**：§IV-A–G（Table II–VII）。原文："Across 75,000 instrumented requests on three CarQA benchmarks, the cascade halves the pure-LLM PTFR at the 95th percentile (P95)"; "Answer quality is scored by an LLM-as-judge protocol on a fixed rubric. Three hundred items were double-blind human-scored"。
- **是否与别篇共用基准**：全自建（CarQA/DuReader 领域专用），**不与别篇共用**；属服务级（RAG 对话）评测，非模型级路由。

## 8. RSI-Router（arXiv 2609.34712）

- **评测数据集/任务 + 规模**：5 个 agentic 基准——**ALFWorld、ScienceWorld、WebShop、SWE-bench Verified、Terminal-Bench 2.0**。固定 disjoint train/val/test：ALFWorld/ScienceWorld/WebShop **各 64/64/64**，SWE-bench Verified **32/32/32**，Terminal-Bench 2.0 **32/32/25**。
- **涉及模型**：大模型 L = **DeepSeek-V4.1-Flash**；小模型 S = **Qwen3.5-9B**；proposal agent = **Codex**（路由策略演化由大模型驱动）；harness = mini-SWE-agent。
- **对比基线**：单模型（DeepSeek-only、Qwen-only）；任务级 **HybridLLM、FrugalGPT、RouteLLM、GraphRouter、Avengers-Pro**；step 级 **Router-R1、MTRouter**；（+Random）。
- **指标**：
  - quality = **task success rate（%）**，WebShop 用 **reward（0–1）**。
  - cost = **USD**（DeepSeek 官方价 $0.30/$1.20 per M input/output；小模型按 1:30 参考比估 $0.01/$0.04 per M，H200 GPU-hour 支持）；含全部测试期 LLM 调用/token（含路由与 skill 上下文）。
  - latency = **未定义**。
- **评测协议**：**G=6 轮、每轮 N=4 个候选**路由策略；Pareto 种群更新保留被支配路由作负例；每测试任务 **3 次评估重复**平均，learned 基线另 **3 个训练 seed** 平均；基准公平性=「达到大模型性能的最小成本」；消融 history 长度（3→4/8/16/全）、直连路由、masking skill。
- **主要结果**：跨 5 基准**平均降本 51.7%**（8.1%–82.2%）；ALFWorld 成功率 **90.62%→98.44%** 且降本 75.3%；Terminal-Bench 2.0 **40.00%→46.67%** 降本 18.0%；WebShop 迭代成本节省 28.5%→65.0%→68.4%→72.5%。
- **证据**：§3（Table 1、Figure 3/4）、Appendix C（Table 2 GPU-hour 测量）。原文："We report task success rate (%) on all benchmarks except WebShop, where we use reward (0–1)"; "Costs are reported in USD using the official DeepSeek-V4.1-Flash input and output prices"。
- **是否与别篇共用基准**：**共用 ALFWorld / WebShop**（与 hera 同源）；**共用 SWE-bench Verified**（与 delegent / structure-aware-uncertainty 交集）。

## 9. Delegent（arXiv 2611.33098）

- **评测数据集/任务 + 规模**：3 个编码（**SWE-bench Verified、SWE-bench Pro、DeepSWE v1.1**；随机采样）+ 5 个检索（**200 BrowseComp-Plus** + **CMASS 4 集**：BrowseComp-Plus/Total Recall QA/DeepSearch QA…）。检索总计 **694 问**；DeepSWE 表内 50 任务；Figure 2 汇总 **350 任务对**。附录 C 给采样方法。
- **涉及模型**：frontier = **GPT-6.1-Sol**（OpenAI API，high effort；消融 **Claude Opus 5.5** xhigh）；本地 SLM = **Qwen3.8-27B-FP8**（工作站 GPU）/ **MiniCPM5-2B**（笔记本），vLLM 自托管；harness 基于 Claude Code（Anthropic Messages API）。
- **对比基线**：**frontier model alone**（同一 harness、默认工具子代理 + Haiku）；sanity：Claude Opus 5.5 alone 解 68% DeepSWE（对齐外部 68.4% 报告值）。
- **指标**：
  - quality = **Solved**（编码=patch 过隐藏测试；检索=GPT-6.1-Sol 低 effort 对金标 judge）。
  - cost = **frontier cost $/task**，`cost=$2·T_in^uncached + $0.10·T_in^cached + $10·T_out`（$/M token，含 reasoning）；SLM 另按 Chutes API $0.039/$1.25 per M 定价。
  - latency = **wall-clock 每任务**（独立报告：DeepSWE 中位 38min vs 25min）。
- **评测协议**：无训练；同一 harness + **稳定 prompt-cache key**（所有节省相对 cached 基线）；上下文 frontier ≤1M token / SLM 131k；turn/time 上限固定（Appendix B）；instruction on/off 消融（Table 3）+ 双 frontier 对照（Table 4）。
- **主要结果**：DeepSWE frontier cost **$2.11→$0.70/任务（-67%）**、任务性能不降；694 检索问 **663 对 663**（正确数相同）而成本 **41%**；2B SLM 亦把 DeepSWE 成本降到 1/3；SLM 按 API 计价后 DeepSWE 总成本仍 **38%**。
- **证据**：§3 Metrics、§4（Table 1/2）、§5（Table 3/4、Figure 2）。原文："cost = $2·T_in^uncached + $0.10·T_in^cached + $10·T_out"; "the frontier model's cost on DeepSWE falls to a third, with no loss in resolved tasks"。
- **是否与别篇共用基准**：**共用 SWE-bench Verified**（与 rsi-router / structure-aware-uncertainty 交集）；BrowseComp/CMASS/DeepSWE 本批独用。

## 10. Structure-Aware Uncertainty（arXiv 2612.22031）

- **评测数据集/任务 + 规模**：函数级 3 个 Python 基准（各 200 任务 = 600）——**BigCodeBench、CodeContests、LeetCodeDataset**；7 模型×3 基准×200 任务×5 采样=21,000 生成，去 4,165 截断 + 100 无 AST → 保留 **16,735 程序**（762,747 对齐行）。RQ4：**SWE-bench Verified**（10 align + 100 eval）+ **SlopCodeBench**（36 例，1 align + 35 eval）。
- **涉及模型**：7 个 open-weight LLM（14B–35B）——**Phi-4-reasoning 14B**（dense, BF16）、**gpt-oss-20b**（21B-A3.6B MoE, MXFP4）、**Devstral Small 2 24B**（AWQ INT4）、**Qwen 3.8 27B**（AWQ INT4）、**Granite 4.2 30B**（MXFP4）、**Nemotron 3.5 Lightning 30B A3B**（NVFP4）、**Ornith 1.5 35B A3B**（NVFP4）；云 LLM = **GLM-5.3**（RQ4）。
- **对比基线**：global 指标基线 **Global Mean/Median/P75/P95/Max、Top-5 token entropy** + 匹配的 Global-only 分类器；RQ4 有 **random trigger / opportunity-matched random** 基线。
- **指标**：
  - quality = **功能正确率**（过全测试=correct；RQ3 用 ROC-AUC 排序；RQ4 用 pass rate / Core Pass Rate / Strict Pass Rate + **Gap Recovery=(Routed−Local)/(Cloud−Local)**）。
  - cost = **cloud API calls + tokens**（算力/计算量、非货币；call share 相对 2,997、input tokens 相对 cloud-only）。
  - latency = **缺失·未定义**（全文 0 命中 latency/delay）。
- **评测协议**：5 样本/任务、**temperature 0.8**、无 top-p/top-k、**固定 seed**；vLLM 0.27.1 导出全词表 softmax；**LOBO**（两源基准训、留一基准测）；每模型独立 Logistic + RandomForest（29 特征，8 全局+9 cell 分位+12 轴向）；统计=两尾 exact binomial sign、BH-FDR(q<0.05)、配对 bootstrap 10,000；RQ4 **10/1 无标签 align**、阈值 10%/25%/50%、单次确定性 run。
- **主要结果**：LOBO 均值 **ROC-AUC 0.7065**（>Global-only 0.6778、>Top-5 0.6573、>Global Max 0.6329）；SWE-bench 路由最险 10–25% edit 抓失败轨迹 **准确率最高 93.8%（Ornith 1.5）/77.8%（Qwen 3.8）**；Qwen 3.8 @25% 得 **8.9% Gap Recovery 仅用 5.44% 云调用**；SlopCodeBench **Core Gap Recovery 53.19%–56.60%、Strict 56.46%–65.86%**，仅用 11.50%–13.15% 云调用、5.74%–6.61% 云输入 token。
- **证据**：§III-A/B/C、§IV-D（Table III/V/XI/XII/XIII）。原文："7 models × 3 benchmarks × 200 tasks × 5 samples … retain 16,735 Python programs"; "A generated program is labeled correct if it passes every test case and incorrect if any assertion, runtime exception, or timeout occurs"。
- **是否与别篇共用基准**：**共用 SWE-bench Verified**（与 rsi-router / delegent 交集）；函数级 3 基准本批独用。

## 11. HybridInfer（arXiv 2609.30270）

- **评测数据集/任务 + 规模**：**210 条提示**（**60 test + 150 train**），确定性 seed 脚本生成；test 按复杂度 **20/20/20、train 50/50/50** 均衡（short-factual / medium-analytical / long-multistep）、跨 5 个技术域；gold 参考由 **Claude Opus 4.8 冻结生成**（test 均值 3,322 字符 / train 3,522）。
- **涉及模型**：on-device = **Llama 3.2 3B**（q4，MLC-LLM，手机 GPU OpenCL）；edge = **Llama 3.1 8B** + 稠密检索（Ollama，局域网工作站）；cloud = **GPT-4o**（API 流式）。设备 = Samsung Galaxy S25+（Snapdragon 8 Elite, Adreno 830）。
- **对比基线**（7 条件 C1–C7）：C1 always on-device、C2 always edge、C3 always cloud、C4 复杂度启发、C5 置信级联、C6 thermal 启发、**C7 训练 Q-table**。
- **指标**：
  - quality = **BERTScore-F1（roberta-large，主）** / ROUGE-L（次）（语义相似，非准确率）。
  - cost = **USD/query**（cloud 0.0053±0.0005、device/edge 0、C7 0.0017）。
  - latency = **每查询总时延(ms) + TTFT** + 吞吐（token/s）+ **wedge rate**（长提示卡死）。
- **评测协议**：state = 热裕量 5 档 × 复杂度 3 箱 = 15 状态（复杂度=word_count+20·multiStepFlag，30/70 阈值）；**128 转移离线 Q-learning**（device 11/edge 64/cloud 53）；奖励 r=w_q·q−w_l·ℓ−w_c·c−w_t·p+b_local；**3 次重复**、真机不插电；配对 Wilcoxon sign-rank 检验。
- **主要结果**：C7 以**最低自适应成本 0.0017 USD/query** 得近云质量（cloud BERTScore 0.8449，C7 显著优于 C4 W=569 p=0.011、C6 W=484 p=0.0015）；吞吐 device 14–24、edge 18、cloud 90–97 token/s；device 28–30s vs cloud 4.8s/edge 12s/C7 9.0s；长提示 **22/40 卡死（55%）**；**核心洞见**：无 b_local 时最优策略退化为全 offload。
- **证据**：§IV（Table I/II、Figure 2/3）。原文："On a real Android benchmark of 210 prompts, the learned router attains significantly higher quality than two hand-tuned heuristics (paired Wilcoxon, p < 0.02) at the lowest cost"; "the phone's thermal headroom and a query-complexity estimate as state"。
- **是否与别篇共用基准**：自建 210 条真机基准，**不与别篇共用**；三阶模型（Llama 3.2 3B / Llama 3.1 8B / GPT 系）与 babr/hera 模型族部分重叠但规模口径不同。

## 12. A Feasibility Condition（arXiv 2611.05394）

- **评测数据集/任务 + 规模**：**无**。这是 position paper，§1/§8 明言："We do not implement or evaluate that architecture here." 仅给数值工作点示例（§6.5：`q=0.6, u=0.05, δ=0.02, ρ=30` → N*≈1.7；`κ*_floor≈0.057`、`κ*_ceil≈0.65`），验证协议为 future work。
- **涉及模型**：无（只讨论冻结 checkpoint 的分层编排，local/edge/regional + datacenter 后盾）。
- **对比基线**：无（无实验）。
- **指标**：理论上定义 **级联误差 E_cascade=(1−q)(1−s)+u·e ≤ u+δ**（质量=误差率/准确率，selective-prediction 风险-覆盖口径）；**成本 = κ=c_L/c_D（架构成本比，抽象 marginal cost，绑定货币可为 money/energy/throughput，§10.1 明言 latency folded into κ）**。
- **评测协议**：无评测；§8.3 仅列出可测试的验证协议（R1 早期退出 headroom 等）作为未来工作。
- **主要结果**：**无实验数字**；核心理论结论 = 可行性条件 `κ < 1−e_q`（命题 1），夹在信号无关下界 κ*_floor 与完美信号上界 κ*_ceil 之间。
- **证据**：§1/§2.4(式 2)/§6.1(式 3,4,5)/§6.5/§10.1、Table 1–3（分类综述）。原文："We do not implement or evaluate that architecture here. This is a position paper"; "Cost is a single scalar, and latency is folded into it."。
- **是否与别篇共用基准**：**无基准**（无法共用）。

---

## 横向小结：为什么这 12 篇不能放进同一张表 / 同一张帕累托图

**结论先行**：12 篇在「评测数据集、质量指标、成本口径、延迟口径、评测单元」五个维度上没有统一标准，任何「同一张表/同一张帕累托图」直接叠加都会是**把不同量纲强行对齐**，得到无意义的对比。分述如下。

**1. 评测数据集几乎不重叠，且「规模单位」混乱。**
- 通用 QA/推理：MMLU（self-ref、babr、consroute、pro-router 文本子集）、GSM8K（self-ref、consroute、pro-router）——但这些只是「同名 benchmark」，各家**取样基数、切分、去重完全不同**（self-ref 用 MMLU val 子集、babr 用 13,936 去重、consroute 经 RouterBench、pro-router 只把文本 4 集当作 15 基准子集）。
- agentic 环境：ALFWorld/WebShop（hera、rsi-router）与 SWE-bench Verified（rsi-router、delegent、structure-aware-uncertainty）重叠，但**评测单元不同**（hera 是 step 级轨迹、rsi-router 是任务级、delegent 是 harness 级、SAU 是 edit 触发路由）。
- 完全自建/独用：hybrid-llm（MixInstruct 20K）、pace（CarQA/DuReader 75k 请求）、hybridinfer（210 真机提示）、feasibility-condition（无）、structure-aware-uncertainty 的函数级 3 基准、pro-router 的 13 个多模态基准、delegent 的 DeepSWE/CMASS、babr 的 HotpotQA。这些**无法横向对齐**。

**2. 质量指标口径差异极大（四个不同家族）。**
- **正确率/成功率**（二值）：self-ref、hera、babr、consroute、rsi-router、delegent、structure-aware-uncertainty。但「正确」的定义逐篇不同：BABR=选项字母/归一化 EM、SAU=过全测试、delegent=隐藏测试或 LLM-judge、ConsRoute=EM 或 LLM-judge、Hera=episode 成功率、RSI=成功率或 reward(WebShop)。
- **语义相似度/评分**（非正确率）：hybrid-llm=BART score（+GPT-4 校验）、hybridinfer=BERTScore-F1/ROUGE-L、pace=LLM-as-judge rubric（+300 双盲人工校准）。
- **排序/面积型路由指标**：pro-router=AUROC/AUARC/AUACC/PGR、structure-aware-uncertainty=ROC-AUC（RQ3）。
- **风险-覆盖/认证口径**：babr=selective risk + automation coverage、feasibility-condition=级联误差率。
- 中间还有一些**复合/相对指标**：consroute 的归一化 Acc/Latency/Cost（0,0–100,100）、SAU 的 Gap Recovery、pro-router 的 PGR。这些「百分比」**分母各不相同**（相对 cloud-only / 相对 small-to-large gap / 相对 2,997 calls），不可互比。

**3. 成本口径五类并存，这是最致命的对不齐。**
- 纯货币 $：pace（token/$）、rsi-router（USD 官方价+1:30 估）、delegent（$/M token 含 prompt-caching）、hera（云 API 费用 10⁻³ $）、hybridinfer（USD/query）。
- 算力/计算量（非货币）：babr（A10 GPU-seconds）、consroute（激活参数×token）、structure-aware-uncertainty（API calls+tokens）。
- 复合（含延迟成分）：self-ref（"GPU hours and latency"）、feasibility-condition（κ 折叠 money/energy/throughput/latency）。
- 效率代理（无量纲，非物理成本）：hybrid-llm（cost advantage=路由到小模型占比）。
- 缺失/未定义货币成本：pro-router（标题提 cost、正文无货币成本）。
- 换句话说，同一横轴「成本」在 12 篇里分别是「$、GPU-seconds、激活参数×token、调用次数占比、API calls」五种完全不同量纲，**连换算系数都只有少量论文给出**（babr 给了 r_A10=$0.203/A10-GPU-hour 附近、rsi-router 给了 1:30）。直接放一张图必然误导。

**4. 延迟口径五选一，且多数缺独立延迟轴。**
- 独立轴/主目标：pace（PTFR/PL，QoE 主目标）、consroute（端到端 latency 进 U）、pro-router（serving latency + 吞吐 + RTT 鲁棒性）、hybridinfer（每查询时延 + TTFT + 吞吐）。
- 并入成本：self-ref、feasibility-condition。
- 仅测量报告（不进目标）：hera、delegent（wall-clock 副作用）。
- 缺失·未定义：babr、rsi-router、structure-aware-uncertainty、hybrid-llm（仅 router 开销验证）。
- 因此**只有 pace / consroute / pro-router / hybridinfer 四篇有「质量-成本-延迟」意义上的三维信息**，其余多数是二维（质量-成本），甚至 feasibility-condition 只有一维理论工作量。同图呈现三维前沿对多数论文根本无从谈起。

**5. 评测单元 / 拓扑口径不可互换。**
- 请求级（单 query 路由一次）：hybrid-llm、pro-router（渐进但仍是 request）、consroute、self-ref、babr（链式/DAG 但单任务轨迹）。
- step 级（每步二值路由）：hera。
- 子任务级（大-小模型角色分工）：rsi-router（subtask 级）、delegent（harness 角色委派）、structure-aware-uncertainty（edit 触发路由）。
- 服务级（非模型路由）：pace（cache/检索/LLM 三级 + filler 控制）。
- 理论/无实现：feasibility-condition。

**结论**：要做「统一帕累托图」只能在**两两同口径的窄子集**内做，例如：
- 「质量-成本」二维 + 统一正确率 + 统一 $ 口径：只有 hera、rsi-router、delegent 勉强可比（但数据集/任务不同，仍需在**同一 benchmark 同一切分上重跑**才可比）。
- 「质量-成本-延迟」三维 + 统一口径：只有 consroute、pace、hybridinfer（外加 pro-router 以吞吐代成本）在概念上接近，但成本单位（激活参数×token vs $/token vs USD/query）仍互不相通。
- 更实际的做法（与 `mapping.md` 的 P0 一致）：**先固定一套「评测单元 + 数据集 + 质量指标 + 成本口径」**（例：RouterBench/LLMRouterBench 上的质量-成本 + AIQ/hypervolume 数值度量 + CARS），再让各路论文方法在同一协议下重跑，而不是从各自论文的数字里直接拼表。