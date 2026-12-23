# Hera 终核（VERIFY）— 以论文原文复核 REVIEW

> 依据：论文原文 `raw/hera.html`（arXiv 2605.24598，全文 dump）为**唯一事实**。
> 本文件逐项复核上一轮 `REVIEW.md` 的结论（符合项 / 降级项 / gap），每条给出三方证据
> （论文原文引用 / 文档 `file:line` / 代码 `file:line`）与偏离归类。只写本文件，
> 不改 `REVIEW.md`/实现代码/共享汇总。复核时间 2026-12-23。
>
> 该文仅有 HTML dump（无 `.txt`），式号（Eq.2/4–11）与正文/Table 1 均从 `raw/hera.html`
> 的 LaTeXML `alttext` 与正文文本直接提取核对。

## 汇总表

| # | 争议点 / REVIEW 结论 | 偏离类型 | 结论 |
|---|---|---|---|
| 1 | 式(4) `X_diff={x|R(τ_c)−R(τ_d)>δ}` | 都不偏离 | 逐字一致 |
| 2 | 式(5) 一致性标签 `y_t=1−𝟙[a^e=a^c]` | 都不偏离（合成降级=实现选择） | 代码以「动作正确性」代理「动作同一性」，在「云恒正确」下与 Eq.5 等价 |
| 3 | 式(6) BCE 冷启动 | 都不偏离 | 逐字一致 |
| 4 | 式(7) 温度缩放采样 `p=σ(ℓ/γ)` | 都不偏离 | 逐字一致 |
| 5 | 式(8)/(9) R̂(d;s)/Ĉ(d;s) 决策条件平均 | 都不偏离 | 逐字一致 |
| 6 | 式(10) ε 偏好三支路 | 都不偏离 | 逐字一致 |
| 7 | 式(11) BCE + IL 正则 `β·‖φ−φ_IL‖²` | 都不偏离 | 逐字一致 |
| 8 | 协调器 `p_φ=σ(ℓ_φ)`、二值决策 | 都不偏离 | 逐字一致 |
| 9 | 降级项（500M→缩小、hidden states→哈希、真机→合成、$→调用次数） | 都不偏离（论文未规定离线替身=实现选择） | 诚实降级、无伪造 |
| 10 | gap1：合成环境状态转移不依赖路由决策 | 论文未规定（实现选择，合成降级） | REVIEW 判定正确 |
| 11 | gap2：IL 用「动作正确性」代理「动作一致性」 | 论文未规定（实现选择，合成降级） | REVIEW 判定正确；见 #2 |
| 12 | gap3：缺失决策跳过偏好标签 | 论文未规定（实现选择） | 论文未说明缺边处理；实现不填 0、已声明 |
| 13 | gap4：完全平局保守选设备 | 论文未规定（实现选择） | 论文 Eq.10 未定义 Ĉ(1)=Ĉ(0) 且回报差在 ε 内的平局；实现已声明 |
| 14 | gap5：延迟仅报告不进目标 + §6.2/Table 1 措辞冲突 | **都不偏离（REVIEW 判定正确）** | RL 目标（Eq.2/8/9/10/11）用云调用次数+回报，不用 latency；§6.2「cost includes … latency」与 Table 1 分列 Cost($)/Time(s) 确为论文内部措辞张力 |

## 逐项展开

### 1. 式(4) `X_diff`（REVIEW 符合项）

**论文原文**（Eq.4）：
> `X_diff = { x | R(τ_c(x)) − R(τ_d(x)) > δ }`

**代码**：`il.py:24-39` `select_x_diff`（`gap = rc − rd`；`if gap > delta`，第 36 行严格 `>`）。

**结论**：**都不偏离**。

### 2. 式(5) 一致性标签（REVIEW 符合项 + gap2）

**论文原文**（Eq.5）：
> `y_t = 1 − 𝟙[a^e_t = a^c_t]`
（`a^e_t ~ π_θd(·|s^c_t, x)` 为设备策略在云轨迹状态上的动作，`a^c_t` 为云动作。）

**代码**：`il.py:42-46` `consistency_label` 用 `device_action_correct` / `cloud_action_correct`
（正确性）而非动作同一性：`return 1 - int(a_device == a_cloud)`。

**结论 / 归类**：**都不偏离（合成降级=实现选择）**。合成环境里 `cloud_action_correct` 恒为
`True`（`environment.py:68-69`）且动作空间唯一正确解，故「设备动作正确 ⟺ 设备动作==云动作」，
代理与 Eq.5 在合成域内**精确等价**；但真实环境（多合法动作）下该代理不成立，README 与
`il.py:9-11` docstring 均已声明。REVIEW 的 gap2 判定正确。

### 3. 式(6) BCE 冷启动

**论文原文**（Eq.6）：
> `L_IL(φ) = −(1/|D_IL|) Σ_{(s_t,x,y_t)∈D_IL} [ y_t log p_φ(s_t,x) + (1−y_t) log(1−p_φ(s_t,x)) ]`

**代码**：`il.py:63-68` `bce_loss_grad`；`train.py:30-65` `train_classifier`（BCE + SGD）。

**结论**：**都不偏离**。

### 4. 式(7) 温度缩放采样

**论文原文**（Eq.7）：
> `p_t^(γ) = σ(ℓ_φ(s_t,x)/γ),  r_φ(s_t,x) ~ Bernoulli(p_t^(γ))`

**代码**：`router.py:43-48` `sample`（`p = sigmoid(logit/temperature)`，第 47 行；
`CLOUD if rng.random() < p`）。

**结论**：**都不偏离**（γ 即 temperature，γ>0 校验 `router.py:45-46`）。

### 5. 式(8)/(9) R̂(d;s) / Ĉ(d;s)

**论文原文**（Eq.8/9）：
> `R̂(d;s) := (1/Σ𝕀[r_φ(s_t^i,x)=d]) Σ 𝕀[r_φ(s_t^i,x)=d] R(τ_i)`；
> `Ĉ(d;s) := … C_{i,t}`，其中 `C_{i,t} := Σ_{t'=t}^T 𝕀[r_φ(s_{t'}^i,x)=1]`（未来云调用数）。

**代码**：`rl.py:74-88` `StateGroup.estimate`（决策条件平均，`np.mean(returns)/np.mean(clouds)`）；
`environment.py:86`（`remaining_cloud = Σ_{tt=t}^{horizon} 𝕀[decision==CLOUD]`）。

**结论**：**都不偏离**。

### 6. 式(10) ε 偏好三支路

**论文原文**（Eq.10）：
> `y(s) := 1  if R̂(1;s)−R̂(0;s) > ε;  0  if R̂(0;s)−R̂(1;s) > ε;  argmin_{d∈{0,1}} Ĉ(d;s)  otherwise`

**代码**：`rl.py:107-129` `preference_label`（第 121–124 行两支回报差分支；第 125–128 行
成本平局分支；第 129 行完全平局保守选 device）。

**结论**：**都不偏离**（三支路与 Eq.10 逐字一致；「完全平局」见 #13）。

### 7. 式(11) BCE + IL 正则

**论文原文**（Eq.11）：
> `L_RL(φ) = −(1/|D_RL|) Σ [ y log p_φ + (1−y) log(1−p_φ) ] + β·‖φ − φ_IL‖₂²`

**代码**：`train.py:59-62`（`loss += beta * Σ diff²`；`grad += 2·beta·diff`，第 61–62 行；
`phi_il_vec` 由 IL 阶段参数快照，`train.py:127`）。

**结论**：**都不偏离**（L2 正则拉向 φ_IL，β 默认 0.1 与论文超参一致，`config.py:20`）。

### 8. 协调器输出 `p_φ=σ(ℓ_φ)`、二值决策

**论文原文**：§5 "binary classification head"；`r_φ(s,x)∈{0,1}`（1=云）。

**代码**：`router.py:33-41`（`logit`/`proba_cloud=sigmoid`/`decide`：`p_cloud>=0.5→cloud`）。

**结论**：**都不偏离**。

### 9. 降级项四件套（REVIEW 降级项）

**论文原文**：§5 "500M-parameter decoder-only Transformer"；输入 `(s_t,x)` 来自轨迹历史编码
（hidden states）；环境 ALFWorld/WebShop/AppWorld；Table 1 云费用（$）。

**代码**（`file:line`）：
- `config.py:14` `HeraConfig`（`d_model=24, n_layers=2`，第 24–25 行缩小规模）；
- `encode.py:43` `DefaultStateEncoder`（哈希回退）、`encode.py:18` `StateEncoder` 接口；
- `environment.py:37` `SyntheticEnvironment`；
- `types.py:19` `Endpoint`（`cost_per_call`/`latency_s` 仅报告，第 23–24 行注释）。

**结论**：**都不偏离**（论文未规定离线替身=**实现选择**；接口已就位、README 已标注、无伪造）。
REVIEW 判定正确。

### 10. gap1：合成环境状态转移不依赖路由决策

**论文原文**：真实 agent 环境（ALFWorld/WebShop/AppWorld）状态随动作分支演进。

**代码**：`environment.py:26-34`（难度序列外生）、`environment.py:77-93` `run_trajectory`（每步
独立判定正确性，状态转移与决策无关）。

**结论**：**论文未规定（实现选择，合成降级）**。REVIEW 判定正确（RL 阶段「决策-回报」因果在
合成下不成立，仅演示可学习性）。

### 11. gap2：IL 用「动作正确性」代理「动作一致性」

见 #2。**结论**：**论文未规定（实现选择，合成降级）**，REVIEW 判定正确。

### 12. gap3：缺失决策跳过偏好标签

**论文原文**：Eq.8/9 的 R̂(d;s)/Ĉ(d;s) 分母为 `Σ𝕀[r_φ=d]`，若某决策 0 次访问则分母为 0、
无定义；论文未说明如何处理该缺边情形。

**代码**：`rl.py:144-145`（`if n1 == 0 or n0 == 0: continue`——不做 0.0 填充，避免「缺数据
即零回报」的系统性偏差；`rl.py:136-137` docstring 说明）。

**结论**：**论文未规定（实现选择）**。REVIEW 判定正确（已声明）。

### 13. gap4：完全平局保守选设备

**论文原文**：Eq.10 的 "otherwise" 分支为 `argmin_d Ĉ(d;s)`，但当 `Ĉ(1;s)=Ĉ(0;s)`（成本也平局）
时 argmin 仍不唯一；论文未定义该边界。

**代码**：`rl.py:129`（`return DEVICE  # 完全平局：保守省云`）。

**结论**：**论文未规定（实现选择）**。REVIEW 判定正确（已声明）。

### 14. gap5：延迟仅报告不进目标 + §6.2/Table 1 措辞冲突（REVIEW gap5 + note 存疑②）

**论文原文**（三方证据）：
- RL 目标不含 latency：Eq.2（§3）为 `min_φ E Σ_t r_φ(s_t,x)`（**云调用次数**）`s.t. E[R(τ)] ≥ E[R(τ_c)]`；
  §5.2 原文 "jointly maximizing end-to-end task success while **minimizing step-level cloud
  invocations**"；Eq.8/9/10/11 只用 `R̂`（回报）与 `Ĉ`（未来云调用次数），无 latency 项。
- Table 1 caption（逐字）："Task success rate, cloud LLM API cost, and end-to-end trajectory
  latency on ALFWorld, WebShop, and AppWorld"，表头分列 `Succ.(%) / Cost(10⁻³ $) / Time(s)`——
  **Cost($) 与 Time(s) 分开**。
- §6.2 正文（逐字）："where **cost includes closed-source cloud API fees and end-to-end latency**"。

**文档**：`REVIEW.md:39`（"延迟仅报告不进目标（§6.2 与 Table 1 措辞冲突已标存疑）"）；
`plan.md:47`（同判定）；`notes/2605.24598-Hera.md:10`（存疑②）。

**代码**：`types.py:23-24,29-30`（`cost_per_call`/`latency_s` "均只被报告、不进入路由优化目标"）；
`router.py:50-69`（`select/rank` 仅在确定性平局键 `(cost_per_call, latency_s, id)` 里用这两字段
作同 tier 端点间的排序，`router.py:60,68`，**不进入 `decide`/RL 奖励**）。

**结论 / 归类**：**都不偏离（REVIEW 判定正确）**。核实三点全部成立：
1. 论文 RL 目标（Eq.2/8/9/10/11）只优化**云调用次数 + 回报**，latency 不进目标 → 「延迟仅报告
   不进目标」成立；
2. Table 1 确实**分列** Cost($) 与 Time(s)，与 §6.2 的「cost includes … latency」措辞**存在论文
   内部张力** → note 的「存疑②」属实、是论文自身的措辞含糊（prose 把 latency 并入 cost，表又分开）；
3. 实现以报告字段保留 latency 且不进决策，忠实于「延迟不进目标」这一主线口径。

---

**终核总结**：Hera 实现与文档的算法实质（Eq.4/5/6/7/8/9/10/11、二值协调器、两阶段 IL+RL）
全部忠实论文原文；REVIEW 的 8 条符合项、4 条降级项、5 条 gap **全部判定正确**（含 gap5 的
延迟不进目标 + §6.2/Table 1 措辞冲突，均经回原文核实成立）。未发现 REVIEW 需纠正之处；
所有 gap 均属「论文未规定=实现选择」或已声明的合成降级，无伪造。