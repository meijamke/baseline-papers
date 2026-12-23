# HybridInfer 端边云三层热感知路由（arXiv 2609.30270）离线复现实现

本目录是论文 *HybridInfer: Thermal-Aware RL Tier Routing for On-Device/Edge/Cloud
LLM Inference*（arXiv 2609.30270，§3.4 综合分 20 · 第 11）路由算法的**离线、纯
Python、仅标准库、可测试复现**。它是 `DeviceRouterBench` 基线之一（issue #73，P1
待办第 6 顺位），范式为**端边云三层热感知路由**：设备 Llama 3.2 3B q4（走 MLC-LLM）、
边缘 Llama 3.1 8B + dense 检索（走 Ollama）、云端 GPT-4o。

> 论文声称代码在 https://github.com/SimranKoul2026/HybridInfer，但**实测 404**
> （无法访问/未公开或已删，见 `notes/2609.30270-HybridInfer.md`），故本目录为
> **论文复现**（本地参考实现），不是接入官方实现。

## 一、算法要点（对应论文，逐项引 `notes/2609.30270-HybridInfer.md`）

- **离线表格 Q-learning**：状态 =（热裕量 5 档 × 复杂度 3 箱）= 15；
  复杂度 = `word_count + 20·multiStepFlag`，两阈值 **30 / 70**；
  动作 = 3 tier（on-device / edge / cloud）；
  奖励 `r = w_q·q − w_l·ℓ − w_c·c − w_t·p + b_local·1[a=on-device]`；
  **128 转移**离线训练。
- **核心洞见**：无 `b_local` 时最优策略退化为**全 offload**，locality bonus 是热感知
  路由有意义的必要条件（demo 有消融验证）。

## 二、输入输出契约（可注入接口）

工单约定：**可注入接口（质量/延迟/成本/热裕量四信号）+ 候选 endpoint → tier 指派**；
合成转移（同已有实现的「可注入接口 + 合成数据」约定）。对应结构：

| 论文/工单概念 | 本实现 | 说明 |
|---|---|---|
| 质量/总延迟/TTFT/成本信号 | `SignalsProvider.signals(tier, complexity_bin) -> TierSignals` | 可注入；默认 `DefaultSignals`（TTFT 默认占位） |
| 热惩罚 | `ThermalPenaltyModel.penalty(tier, headroom_bin) -> float` | 可注入；默认 `DefaultThermalPenalty` |
| 观测（热裕量 + 词数 + 多步） | `Observation(word_count, multi_step, thermal_headroom)` | 决定状态 |
| 状态 | `state_index(headroom_bin, complexity_bin)` ∈ [0,14] | 5×3=15 |
| 动作 | `Tier`（on-device/edge/cloud，下标固定 0/1/2） | 3 tier |
| 转移 | `Transition(state, action, reward, next_state)` | 合成生成 |
| 路由结果 | `RoutingDecision(state, tier, signals, q_values)` | tier 指派 |

```python
from hybridinfer import (
    HybridInferRouter, make_synthetic_transitions, learn_offline_q,
    Observation, Tier,
)

# 1) 128 条合成转移（种子可复现）→ 离线表格 Q-learning（15×3）
q = learn_offline_q(make_synthetic_transitions(seed=0))
router = HybridInferRouter(q)

# 2) 推理时路由：观测 → 状态 → argmax Q → tier
d = router.route(Observation(word_count=12, multi_step=False, thermal_headroom=4))
print(d.tier, d.signals.quality, d.signals.latency_ms, d.signals.ttft_ms, d.signals.cost_usd)
```

## 三、质量 / 成本 / 延迟口径（逐字引原文）

口径判定与 `notes/2609.30270-HybridInfer.md`、`成本延迟口径辨析.md` 一致
（后者记：成本=纯货币 USD/query、**否**含延迟、延迟=A 独立轴）：

- **质量**（笔记原文）：*「冻结 gold 参考答案（Claude Opus 4.8 生成，210 条）评分，
  主指标 **BERTScore-F1 (roberta-large)**、次指标 ROUGE-L（**语义相似度而非准确率**）」*。
  本实现 `quality` ∈ [0,1]，即 BERTScore-F1 语义相似度（非准确率）。
- **成本**（笔记原文）：*「每查询货币成本 USD/query（cloud GPT-4o 0.0053±0.0005；
  on-device/edge 0.0000；C7 路由 0.0017）；奖励项 c 归一化（归一化公式未逐字给出，
  实测单位 USD/query）」*。＝ **纯货币（USD/query）**，**不含延迟成分**（延迟独立轴）。
- **延迟**（笔记原文）：*「每查询总延迟(ms) + TTFT；cloud 6303ms、edge 17991ms、
  on-device 28522ms、C7 19124ms；吞吐 token/s（on-device 冷 14–24、edge 18、
  cloud 90–97）」*。＝ **A 独立轴**（总延迟 ms + TTFT 两项）。本实现把两项**分开建模**：
  总延迟进奖励 `w_l·ℓ` 项（`latency_ms`），TTFT 作为独立字段 `ttft_ms` 随信号在
  路由/报告链路传递、**不并入奖励**（论文奖励式的 ℓ 未明言是否含 TTFT，本实现不替
  论文补权重/组合方式）；TTFT 数值 notes 未给、无法二次核实，默认值与质量一样是
  **文档化占位、非论文数值**。

**帕累托维度**：质量(BERTScore-F1) × 延迟(ms) × 成本(USD/query) **三维齐全**，另多
一条正交「热裕量/热惩罚」维度。端边云三层，与 edge-router 完全对齐；去掉成本轴可退化
出端端 2D（质量-延迟）。

## 四、运行与测试

无第三方依赖（仅标准库）。需要 Python ≥ 3.9 与 pytest。

```bash
cd implementations/hybridinfer
python -m pytest -q          # 51 个单测（契约级，离线确定性）
python -m hybridinfer        # 端到端 demo（合成转移 → Q-learning → 策略表 + b_local 消融）
```

demo 示例输出（固定种子可复现）：

```
合成 128 条转移（seed=0）→ 离线表格 Q-learning（15×3）

学习到的策略（行=热裕量 h0..h4，列=复杂度 simple/medium/complex）：
              simple    medium   complex
        h0      edge      edge     cloud
        h1      edge      edge     cloud
        h2      edge      edge     cloud
        h3    on-dev      edge     cloud
        h4    on-dev    on-dev     cloud

核心洞见消融（b_local）：
  b_local=0   → 选 on-device 的状态数： 0（全 offload）
  b_local>0   → 选 on-device 的状态数： 3
```

可见：复杂度越高越往 cloud 走；同复杂度下热裕量越高越敢 on-device；去掉 locality
bonus 后 on-device 完全消失（全 offload）。

## 五、复现性

所有随机性来自显式种子：`make_synthetic_transitions(seed=...)` 生成同一份转移、
`learn_offline_q` 无随机性（超参确定即结果确定）。固定种子即完全可复现（单测
`test_reproducible_with_seed`、`test_deterministic`、`test_demo_is_deterministic` 覆盖）。

## 六、fidelity 边界（务必读，诚实标注）

本实现是论文的**结构复现**，不是论文实验的复跑。逐项对照，均为**显式降级、不伪造**：

| 论文成分 | 论文原实现 | 本实现离线替代 | 边界说明 |
|---|---|---|---|
| 状态空间 | 热裕量 5 档 × 复杂度 3 箱 = 15 | `state.py` 逐字实现（word_count+20·multiStepFlag，阈值 30/70） | 复杂度分箱/阈值**逐字保留**。 |
| 动作 | 3 tier | `Tier`（on-device/edge/cloud） | 与论文一致。 |
| 奖励 | `w_q·q−w_l·ℓ−w_c·c−w_t·p+b_local·1[a=on-device]` | `compute_reward` 逐项实现 | 结构**逐字保留**；但权重 `w_q/w_l/w_c/w_t/b_local` 论文**未逐字给出**，本实现用文档化默认值。 |
| 质量 q | 真实 BERTScore-F1 (roberta-large) | `DefaultSignals` 占位质量（0.94/0.86/0.82 …，按 cloud≥edge≥on-device 单调） | 笔记**未给逐 tier 质量数值**；占位值仅用于结构复现，接真实 BERTScore 只需替换 `SignalsProvider`。 |
| 延迟 ℓ | 实测总延迟 ms + TTFT | `DefaultSignals`：总延迟 6303/17991/28522 ms；TTFT 独立字段 `ttft_ms` 默认 0 | 三档总延迟**引论文实测**；TTFT 单独建模为 `ttft_ms`，但 notes **未给数值、无法二次核实**，默认 0 为文档化占位**非论文数值**（真实值经 `SignalsProvider` 注入）。 |
| 成本 c | 实测 USD/query（cloud 0.0053±0.0005，on-device/edge 0） | `DefaultSignals`：0.0053/0.0/0.0 | **引论文实测**；奖励项 c 归一化公式论文**未逐字给出**，本实现用文档化参考值 `cost_ref_usd=0.0053` 缩放。 |
| 热惩罚 p | 论文未逐字给出 p 表达式 | `DefaultThermalPenalty`：on-device 裕量越低惩罚越大、edge/cloud=0 | 文档化解释（on-device 本机产热），**非论文原文**。 |
| 转移数据 | 真实部署轨迹（60 test prompt） | `make_synthetic_transitions`：128 条合成转移，行为策略=均匀随机，热漂移确定性 | 真实轨迹不可得（代码 404）；合成数据仅验证管线与可复现性。 |
| Q-learning | 离线表格 Q-learning | `learn_offline_q`（批量更新，alpha/gamma/sweeps 可注入） | 算法结构一致；超参默认文档化。 |

**因此：本实现产出的 Q 值、策略与论文报告的 C7 路由数值（cost 0.0017 / 延迟 19124ms）
不可直接比较**，但「15 状态 × 3 动作 → 表格 Q-learning → 三层热感知路由 + locality
bonus 必要性」这一算法结构与工单的可注入接口均按论文口径实现。

另需如实标注的论文自身存疑点（引自笔记）：① 单作者独立预印本、无同行评审；② 元数据
日期与编号矛盾；③ 样本极小（128 训练转移、60 test prompt、C7 n=87）；④ gold 用
Claude Opus 4.8 特定版本号；⑤ 奖励 c 归一化公式未给；⑥ on-device 结论绑定
MLC-LLM+Adreno 工具链。

## 七、目录结构

```
implementations/hybridinfer/
├── pyproject.toml             # 包 hybridinfer；deps 无（仅标准库）；test=pytest
├── README.md                  # 本说明（含 fidelity 边界）
├── .gitignore
├── hybridinfer/
│   ├── __init__.py            # 公共 API
│   ├── __main__.py            # python -m hybridinfer 入口
│   ├── models.py              # 可注入接口契约（Tier/信号/观测/转移/Q 参数/决策）
│   ├── state.py               # 15 状态：热裕量 5 档 × 复杂度 3 箱 + 下标映射
│   ├── signals.py             # 信号注入接口 + 默认信号 + 热惩罚 + 奖励函数
│   ├── qlearning.py           # 离线表格 Q-learning + 贪心策略
│   ├── synthetic.py           # 128 条合成转移（种子可复现）
│   ├── router.py              # HybridInferRouter：观测 → 状态 → argmax Q → tier
│   └── offline.py             # 端到端离线 demo（含 b_local 消融）
└── tests/
    ├── test_models.py         # 契约单测
    ├── test_state.py          # 15 状态 / 阈值 30·70 / 双向映射
    ├── test_signals.py        # 奖励公式 / 热惩罚 / locality bonus / 默认信号
    ├── test_ttft.py           # H17 回归：TTFT 单独建模 / 默认占位 / 可注入 / 不并入奖励
    ├── test_qlearning.py      # 表形状 / 更新公式 / 收敛 / 确定性
    ├── test_synthetic.py      # 128 转移 / 可复现 / 热漂移一致性
    ├── test_router.py         # argmax 路由 / 注入信号 / 批量
    └── test_offline.py        # 三层覆盖 / b_local 消融 / demo 确定性
```

依赖仅标准库；可选 `pytest` 跑单测。
