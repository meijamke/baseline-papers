# Hera（arXiv 2605.24598）— step 级设备-云路由参考实现

> 论文：*Hera: Learning Long-Horizon Coordination for Device-Cloud Collaborative LLM Agents*（https://arxiv.org/abs/2605.24598）。
> 本目录是**论文复现**（论文无官方代码，SELECTION.md 标「无公开代码 → 论文复现，高工作量」）。
> 纯 Python + numpy，离线可跑，不依赖网络 / 真机 / 付费 API。

## 一、算法要点（对应论文 §5，逐式）

Hera 是 **step 级设备-云协调器**：长程 agent 任务每步二值路由到「设备小模型 / 云端大模型」。
本体 = decoder-only Transformer + 二分类头，输出 logit ``ℓ_φ(s,x)``，云概率 ``p_φ = σ(ℓ_φ)``（Bernoulli 参数）。

两阶段训练：

1. **IL 冷启动（§5.1，Eq.4-6）**
   - 选出设备-云回报差距超过阈值的任务 ``X_diff = {x | R(τ_c(x)) − R(τ_d(x)) > δ}``（Eq.4）。
   - 对云轨迹状态 ``s^c_t`` 重放设备策略，一致性标签 ``y_t = 1 − 𝕀[a^e_t = a^c_t]``（Eq.5）：设备与云不一致 → 路由云。
   - 用 BCE 训练二分类器（Eq.6）。
2. **cost-aware RL + state grouping（§5.2，Eq.7-11）**
   - 温度缩放 Bernoulli 采样 rollout（Eq.7）：``p^(γ) = σ(ℓ/γ)``，``γ`` 越大越随机。
   - 把 N 条 rollout 的「同一状态」分组，估计**决策条件**的期望回报与期望未来云调用（Eq.8/9）：
     ``R̂(d;s)``、``Ĉ(d;s)``，其中 ``C_{i,t} = Σ_{t'=t}^T 𝕀[r_φ(s_{t'},x)=1]``（含当前步的未来云调用数）。
   - ε 偏好标签（Eq.10）：
     ```text
     y(s) := 1,                        if R̂(1;s) − R̂(0;s) > ε   (路由云)
     y(s) := 0,                        if R̂(0;s) − R̂(1;s) > ε   (路由设备)
     y(s) := argmin_{d∈{0,1}} Ĉ(d;s),  否则（平局选未来云调用更少者）
     ```
   - BCE + IL 正则更新（Eq.11）：``L_RL = BCE(D_RL) + β·‖φ − φ_IL‖²``。

论文 §5.2 脚注 1 明确：**用轨迹回报与成本作强化信号，但通过诱导的 step 级分类目标优化路由，而非策略梯度**——故本实现的两阶段都是监督式二分类更新。

## 二、质量 / 成本 / 延迟口径（精确，引原文）

- **质量**：任务成功率（每任务 0/1，%）——原文 *"the average task success rate"*；RL 侧用 trajectory return ``R(τ_i)``。
- **成本**：两层——
  1. RL 侧 = **云调用次数**（*"minimizing step-level cloud invocations"*）；
  2. 评测侧 = **闭源云 API 费用**（美元，Table 1 *"Cost (10⁻³ $)"*，如 cloud-only 11.7/14.7/43.8 ×10⁻³ $）。
- **延迟**：**端到端轨迹延迟（秒，墙钟）**，Table 1 *"Time (s)"*。**延迟仅被测量报告、不进 RL 奖励/优化目标**。

> 口径判定（与 `notes/2605.24598-Hera.md`、`成本延迟口径辨析.md` 一致）：
> 质量-成本二维帕累托，延迟=独立报告轴（不进目标）；§6.2 一句 *"cost includes closed-source cloud API fees and end-to-end latency"* 与 Table 1 分列 Cost($)/Time(s) 冲突，属**措辞含糊**，使用须标注。

## 三、对外接口（工单验收口径）

```
输入：观测（当前步观测 + 轨迹历史，可注入） + 候选 endpoint 列表
输出：每步选中的 endpoint（或排序）
```

```python
from hera.types import Observation, Endpoint
from hera.router import HeraRouter

obs = Observation(features=np.array([0.8, 0.5, 1.0, 0.0]), text="...")  # 可注入特征或文本
endpoints = [
    Endpoint("device-mnn", "device", cost_per_call=0.0, latency_s=0.005),
    Endpoint("cloud-api",  "cloud",  cost_per_call=0.006, latency_s=0.9),
]
chosen = router.select(obs, endpoints)   # 确定性：按二值决策选同 tier 端点
ranked = router.rank(obs, endpoints)     # 排序
```

- 端点 ``tier ∈ {"device","cloud"}`` 决定设备/云归类；``cost_per_call`` / ``latency_s`` 是评测口径（只报告，不进目标）。
- ``router.decide(obs)`` 返回 ``{0,1}`` 二值决策；``router.sample(obs, temperature, rng)`` 是 Eq.7 的探索采样。

## 四、运行与测试

```bash
# 依赖：numpy（pytest 仅测试用）
python demo.py          # 合成环境 → 两阶段训练 → select 接口演示
python -m pytest -q     # 40 个单测
```

单测覆盖（含工单验收三项）：
- **二分类头前向**：logit→sigmoid→p∈(0,1)、决策阈值、单步/历史序列、手写反向的梯度检查；
- **ε 偏好标签**：Eq.10 三支路、ε 控 trade-off、Eq.8/9 决策条件平均、缺失决策跳过；
- **种子复现**：固定种子复现同一轨迹路由决策与模型参数；
- 另有 IL 冷启动、RL rollout、合成环境、select 接口等测试。

## 五、fidelity 边界（离线降级设计，不伪造）

论文依赖的输入/资源在离线环境拿不到，按工单要求做**可注入接口 + 合成测试数据**，边界如下：

| 论文设定 | 本实现 | 边界说明 |
|---|---|---|
| 500M decoder-only Transformer | 同架构族、规模缩小的 Transformer（默认 `d_model=24, n_layers=2`，可配置） | 结构忠实（embedding→因果 self-attention+FFN block→二分类头），**参数量不复现**；手写反向通过梯度检查验证 |
| 输入 ``(s_t, x)`` 来自大模型对轨迹历史的编码（hidden states） | 可注入 `StateEncoder`；默认用观测自带特征或文本确定性哈希 | **不接真机 hidden states / logprobs**；真实部署需替换 `StateEncoder` |
| ALFWorld/WebShop/AppWorld 真机轨迹 | 确定性合成环境（每步难度序列；设备仅能正确完成 `difficulty ≤ device_capacity` 的步，云恒正确） | **非真实任务**；合成环境在观测特征里显式放入难度/“需要云”信号，仅用于离线演示算法可学习性 |
| 训练/离线拟合需 GPU、多步 rollout | 纯 numpy 前向+反向、小规模离线拟合 | **不跑 GPU**；规模、步数、rollout 数均缩小 |
| 评测侧云 API 费用 $（Table 1） | 以「云调用次数」（RL 侧）与端点可配置 `cost_per_call`（评测口径）表达 | 不接真实付费 API；无真实定价映射 |
| 端到端轨迹延迟 Time(s) | 端点可配置 `latency_s`，仅报告、不进目标 | 忠实于「延迟不进优化目标」 |

**其余有意简化**：
- 合成环境的状态转移不依赖路由决策（难度序列外生）——相对真实 agent 环境（状态随动作分支）是简化；`Observation.history` 与 `_features_seq` 已支持把轨迹历史纳入输入，真实部署可注入。
- 合成环境用「动作正确性」代理 IL 的「动作一致性」（云动作恒为正确动作，故设备动作正确 ⟺ 与云一致）。
- Eq.8/9 需要两个决策的条件平均，某决策 0 次访问的状态不派生偏好标签（不做 0.0 填充，避免引入系统偏差）。

## 六、目录结构

```
implementations/hera/
├── hera/            # 包：config / types / encode / nn / model / router / environment / il / rl / train
├── tests/           # pytest 单测（40 个）
├── demo.py          # 离线演示
├── pyproject.toml   # 依赖 numpy + pytest 配置
└── README.md
```
