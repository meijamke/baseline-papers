# RSI-Router 子任务级进化路由（arXiv 2609.34712）离线复现实现

本目录是论文 *RSI-Router: Evolving Subtask-Level LLM Routing and Skills*
（arXiv 2609.34712，§3.4 综合分 28 · 第 8）路由算法的**离线、纯 Python、可测试复现**。
它是 `DeviceRouterBench` 基线之一（issue #72，P1 待办第 3 顺位），范式为
**大-小模型任务内协同的子任务级路由**：大模型 L=DeepSeek-V4.1-Flash、小模型 S=Qwen3.5-9B。

> 论文无公开代码/权重（`notes/2609.34712-RSI-Router.md` 诚实标注：*「无 GitHub/代码 URL，
> 未见代码/权重发布」*），故本目录为**论文复现**（本地参考实现），不是接入官方实现。

## 一、算法要点（对应论文，逐项引 `notes/2609.34712-RSI-Router.md`）

RSI-Router 用**递归自改进演化**（G=6 轮，每轮四阶段）从轨迹中「长」出一个子任务级路由器：

- **Stage ① Subtask Mining**：从轨迹挖掘**子任务定义 + 识别规则**；
- **Stage ② Routing Strategy Evolution**：并行生成 **N=4** 个模型分配候选；
- **Stage ③ Model-Specific Skill Evolution**：对比大模型-only 轨迹诊断**失败/冗余**，
  生成**子任务-模型专属 skill**；
- **Stage ④ Pareto-Optimal Router Selection**：验证集**性能+成本**更新帕累托种群，
  **被支配路由作负例**。

推理时**小模型当路由器**，依**前 3 步历史**预测子任务 → 选模型 → 拼 skill。
演化在论文中由大模型 proposal agent（Codex）驱动——这是本实现与论文的最大分歧点，
见 §六 fidelity 边界。

## 二、输入输出契约（可注入接口）

工单约定：**可注入接口（子任务定义 + 识别规则 + 路由策略 + 模型专属 skill）+
候选 endpoint → subtask → 模型指派**。对应数据结构见 `rsi_router/models.py`：

| 论文/工单概念 | 本实现 | 说明 |
|---|---|---|
| 子任务定义 | `SubtaskDefinition(name, description)` | Stage ① 产物 |
| 识别规则 | `IdentificationRule(subtask, keywords)` | 对历史文本打分 |
| 路由策略 | `RoutingStrategy(assignment: subtask→model)` | Stage ② 候选、Stage ④ 种群个体 |
| 模型专属 skill | `Skill(subtask, model, text, boost)` | Stage ③ 产物 |
| 完整知识包 | `RouterKnowledge(subtasks, rules, strategy, skills)` | 可注入接口 |
| 候选 endpoint | `Endpoint(name, model, tier)` | 大模型=云/边、小模型=端 |

```python
from rsi_router import (
    make_synthetic_datasets, evolve_router, route,
    RuleBasedSubtaskPredictor, make_default_endpoints,
)

# 1) 合成轨迹（种子可复现）→ G 轮四阶段演化
mining, validation = make_synthetic_datasets(seed=0)
result = evolve_router(mining, validation, g=6, n=4, seed=0)

# 2) 推理时路由：小模型当路由器，依前 3 步历史预测子任务 → 选模型 → 拼 skill
d = route(
    ["translate the phrase good morning into Spanish"],
    result.knowledge, RuleBasedSubtaskPredictor(), make_default_endpoints(),
)
print(d.subtask, d.model, d.endpoint.name, d.skill_text)  # translation small on-device ...
```

## 三、质量 / 成本 / 延迟口径（逐字引原文）

口径判定与 `notes/2609.34712-RSI-Router.md`、`成本延迟口径辨析.md` 一致：

- **质量**（§3.1 原文）：*"We report task success rate (%) on all benchmarks except
  WebShop, where we use reward (0–1)."* ＝ 成功率（%）/ 奖励（0–1）。本实现 `quality`
  即成功率（均值 0/1，与 WebShop 平均 reward 同公式）。
- **成本**（§3.1 原文）：*"Costs are reported in USD using the official
  DeepSeek-V4.1-Flash input and output prices. We estimate the corresponding
  small-model prices using a fixed 1:30 reference ratio informed by GPU-hour
  measurements on H200 … Costs include all test-time LLM calls and tokens, including
  subtask routing and skill context."* ＝ **纯货币（$/token）**；小模型按 **1:30 固定
  参考比**换算；**含全部测试期 LLM 调用/token（含路由与 skill 上下文）**。
- **延迟**：**论文未明确定义**（全文为「性能-成本」二元框架，无端到端延迟/TTFT）。
  延迟三选一 = **C 缺失·未定义**，如实标注，不补、不猜。

**帕累托维度**：质量（成功率/reward）× 成本（USD）**二维，无延迟维**。
端边云映射：大模型≈云/边、小模型≈端，子任务级分工。

> 注意：`notes/2609.34712` 只给了「DeepSeek-V4.1-Flash 官方价 + 小模型 1:30」口径，
> **未给出具体美元单价**。本实现把单价做成**可注入参数**（`Pricing`），默认用**文档化
> 占位价**（大模型输入 1.00 / 输出 2.00 USD per 1M token，小模型 = × 1/30），仅用于
> 结构复现与帕累托维度计算；接真实官方价只需替换 `Pricing`。

## 四、运行与测试

无第三方依赖（仅标准库）。需要 Python ≥ 3.9 与 pytest。

```bash
cd implementations/rsi-router
python -m pytest -q          # 44 个单测（契约级，离线确定性）
python -m rsi_router         # 端到端 demo（合成轨迹 → 演化 → 帕累托 → 推理路由）
```

demo 示例输出（固定种子可复现）：

```
演化 6 轮，帕累托前沿 5 条，负例 8 条。
  all-small      quality=0.6250  cost_usd=0.000080
  greedy         quality=0.9688  cost_usd=0.000631
  perturb-retrieval quality=1.0000  cost_usd=0.000862
  ...
选中 router：greedy（quality=0.9688, cost_usd=0.000631）
```

可见「全大模型」被更便宜的同等质量路由支配（负例），帕累托前沿给出质量-成本折衷。

## 五、复现性

所有随机性来自显式种子：`make_synthetic_traces(seed=...)` 生成同一份数据、
`evolve_router(seed=...)` 用同一 RNG 与确定性规则式演化。固定种子即完全可复现
（单测 `test_traces_are_reproducible_with_seed`、`test_run_demo_is_deterministic` 覆盖）。

## 六、fidelity 边界（务必读，诚实标注）

本实现是论文的**结构复现**，不是论文实验的复跑。论文的演化由 **Codex proposal agent
驱动**，离线环境不可得——这是工单明示的降级（*「演化 agent 离线不可得 → 注入接口 +
合成降级规避」*）。逐项对照，均为**显式降级、不伪造**：

| 论文成分 | 论文原实现 | 本实现离线替代 | 边界说明 |
|---|---|---|---|
| 轨迹 | 真实 agentic benchmark 轨迹 | `make_synthetic_traces`：6 个子任务 × 难度参数 → 合成「大/小模型成功与否」 | 无真实 LM；成功位是显式合成的，仅用于验证管线与可复现性。 |
| Stage ① Subtask Mining | Codex 从轨迹挖掘定义+规则 | `RuleBasedSubtaskMiner`：按子任务标签分组 + 判别性关键词（in_frac−out_frac） | **按合成标签分组**（论文是无监督 LLM 挖掘）；挖掘确定性、幂等。 |
| Stage ② Routing Strategy Evolution | Codex 并行提议 N=4 分配候选 | `generate_routing_candidates`：全大/全小/贪心/贪心+扰动（种子 RNG） | 候选由启发式+种子噪声生成，非语言模型提议。 |
| Stage ③ Skill Evolution | Codex 诊断失败/冗余并生成 skill | `evolve_skills`：模板化文本 + 合成 `boost=0.05` 收益 | skill 文本是模板拼接、收益是显式合成参数，非真实质量提升。 |
| Stage ④ Pareto Selection | 验证集性能+成本更新种群，被支配路由作负例 | `pareto_select` + 负例集合（跨轮去重） | 帕累托机制**逐字实现**；但质量/成本数值来自合成打分。 |
| 推理路由器 | 小模型（Qwen3.5-9B）当路由器 | `SubtaskPredictor` 接口 + `RuleBasedSubtaskPredictor`（规则打分 argmax） | 接真实小模型只需替换 predictor；路由决策结构不变。 |
| 成本 | 官方 DeepSeek-V4.1-Flash 价 + 小模型 1:30 | `Pricing` + `route_cost_usd`：单价可注入、占位默认价 | 1:30 与「含路由+skill 上下文」**逐字保留**；单价是占位价（笔记未给具体数字）。 |
| 延迟 | 未定义 | 未实现独立延迟轴 | 如实反映「延迟未定义」，bench 端需延迟需外部补测。 |

**因此：本实现产出的成功率、成本、帕累托前沿与论文报告数值不可直接比较**，但
「G 轮四阶段演化 → 质量×成本帕累托（被支配作负例）→ 前 3 步历史预测子任务选模型拼
skill」这一算法结构与工单的可注入接口均按论文口径实现。**演化由 LLM 驱动的部分，离线
只能以合成/注入策略替代，不能声称是真实 LLM 演化。**

## 七、目录结构

```
implementations/rsi-router/
├── pyproject.toml             # 包 rsi-router；deps 无（仅标准库）；test=pytest
├── README.md                  # 本说明（含 fidelity 边界）
├── rsi_router/
│   ├── __init__.py            # 公共 API
│   ├── __main__.py            # python -m rsi_router 入口
│   ├── models.py              # 可注入接口契约（子任务/规则/策略/skill/endpoint/轨迹）
│   ├── synthetic.py           # 合成轨迹 + 默认 endpoint/知识包
│   ├── mining.py              # Stage ① Subtask Mining（规则式）
│   ├── evolution.py           # Stage ②③④ + G 轮四阶段主循环
│   ├── cost.py                # 成本模型（USD，1:30，含路由+skill 上下文）
│   ├── router.py              # 推理路由（可注入 predictor）
│   └── offline.py             # 端到端离线 demo
└── tests/
    ├── test_models.py         # 契约单测
    ├── test_synthetic.py      # 合成数据可复现/一致性
    ├── test_mining.py         # 挖掘判别性/幂等
    ├── test_cost.py           # 1:30 / 成本公式 / skill+路由计入
    ├── test_evolution.py      # 候选/skill/帕累托/G 轮循环
    ├── test_router.py         # 预测器/路由/skill 拼接/兜底
    └── test_offline.py        # 端到端 demo 结构/确定性
```

依赖仅标准库；可选 `pytest` 跑单测。