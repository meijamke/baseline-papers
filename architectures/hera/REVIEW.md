# Hera 实现审视（REVIEW）— 实现是否符合架构方案

> 据 `plan.md`（论文）/`views.md`（架构方案）逐项对照 `implementations/hera/` 代码。
> 结论 = 符合 / 部分符合 / 不符合；每条给证据（`文件:行号/函数`）+ 建议。本轮只列 gap、不改代码。
> 测试实测（2026-12-23）：hera **40 passed**。

## 结论

**部分符合。** 两阶段 IL+RL、ε 偏好式(10)、R̂/Ĉ 决策条件估计、BCE+IL 正则均按论文实现；协调器规模（500M→缩小）、输入（hidden states→哈希回退）、环境（真机→合成）显式降级，**无伪造**。

## 符合项（据论文一致）

| 论文成分 | 证据 | 判定 |
|---|---|---|
| 式(4) `X_diff = {x | R(τ_c)−R(τ_d)>δ}` | `il.py:24 select_x_diff` | ✅ 一致 |
| 式(5) 一致性标签 `y_t=1−1[a^e=a^c]` | `il.py:42 consistency_label` | ✅ 一致 |
| 式(6) BCE 冷启动 | `il.py:63 bce_loss_grad`、`train.py:30 train_classifier` | ✅ 一致 |
| 式(7) 温度缩放采样 `p=σ(ℓ/γ)` | `rl.py:25 rollout_decisions` + `router.py:43 sample` | ✅ 一致 |
| 式(8)/(9) R̂(d;s)/Ĉ(d;s) 决策条件平均 | `rl.py:74 StateGroup.estimate` | ✅ 一致 |
| 式(10) ε 偏好三支路 | `rl.py:107 preference_label` | ✅ 一致 |
| 式(11) BCE + IL 正则 `β·‖φ−φ_IL‖²` | `train.py`（RL 阶段带 IL 正则的 `train_classifier`） | ✅ 一致 |
| 协调器输出 `p_φ=σ(ℓ_φ)`、二值决策 | `router.py:33 logit` / `router.py:36 proba_cloud` / `router.py:39 decide` | ✅ 一致 |

## 降级项（fidelity 边界，README 第五节已标注）

| 论文 | 实现替代 | 证据 |
|---|---|---|
| 500M decoder-only Transformer | 缩小规模（`d_model=24, n_layers=2`） | `config.py:14 HeraConfig`、`model.py:21 HeraModel` |
| 输入 = 大模型轨迹编码（hidden states） | `DefaultStateEncoder` 哈希回退 | `encode.py:43` |
| ALFWorld/WebShop/AppWorld | `SyntheticEnvironment` 难度序列 | `environment.py:37` |
| 云 API 费用 $（Table 1） | 云调用次数 / `cost_per_call`（仅报告） | `types.py:19 Endpoint` |

## gap / 偏差 / 风险

1. **合成环境状态转移不依赖路由决策**（难度序列外生）：相对真实 agent 环境（状态随动作分支）是简化。→ 风险：RL 阶段「决策-回报」因果在合成环境下不成立，仅演示算法可学习性。
2. **IL 用「动作正确性」代理「动作一致性」**（`il.py:42`、README）：云动作恒为正确动作，故「设备动作正确 ⟺ 一致」；真实环境不严格等价。
3. **缺失决策跳过偏好标签**（`rl.py:144-145`：`n1==0 or n0==0 → continue`）：论文未说明缺边处理，实现不做 0.0 填充（避免系统偏差），属有意选择、已声明。
4. **完全平局保守选设备**（`rl.py:129`）：论文未定义该边界，实现做了选择并声明。
5. **延迟仅报告不进目标**（§6.2 与 Table 1 措辞冲突已标存疑）：`Endpoint.latency_s`（`types.py:30`）只在 `select/rank` 的确定性平局键里使用（`router.py:60`），不进入 `decide`/RL 奖励。

## 建议（本轮不改）

- 接真实 `StateEncoder`（`encode.py:18` 接口已就位）与真实环境后，第 1、2 条简化自动消除。
- 规模参数可回填 `d_model/n_layers` 至 500M 级（`config.py:24-25`）。
- 延迟/费用轴由 bench 侧注入（`Endpoint.cost_per_call`/`latency_s`），不改变路由决策。