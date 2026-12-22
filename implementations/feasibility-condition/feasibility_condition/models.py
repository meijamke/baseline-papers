"""可注入接口契约（数据类 + 校验）。

论文 *A Feasibility Condition for Confidence-Gated Tiered LLM Inference*
（arXiv 2611.05394，Table 1 记号）把「何时值得做置信门控分层推理」建模为一个二元检验
（ROC 操作点 `(f, s)`）＋一个架构成本比 `κ = c_L / c_D`。本模块定义这些可注入的
小对象：工作量、成本模型、ROC 操作点。所有数值型字段在构造时校验取值范围，违例即
`ValueError`（符合「可注入参数 → 判定」的契约，坏输入不静默吞掉）。
"""

from __future__ import annotations

from dataclasses import dataclass


def _check_probability(name: str, value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    if not (lo <= value <= hi):
        raise ValueError(f"{name} 必须在 [{lo}, {hi}]，得到 {value!r}")
    return value


@dataclass(frozen=True)
class Workload:
    """一个 workload 的三元组（Table 1 记号）。

    - ``q``：前向（小）模型在该 workload 上的准确率 ``q = accuracy of the forward
      (small) model on the workload``。
    - ``u``：数据中台后盾模型的误差率 ``u = error rate of the datacenter backstop
      model``（§2.3/Table 1）。
    - ``delta``：可容忍的超出后盾基线的超额误差 ``δ = tolerated excess error over
      the backstop baseline``（Table 1）。

    论文 §6.1 假定**非退化区** ``0 < δ < (1-q) - u``（即 ``(1-q) > u``：前向模型比
    后盾更差、且 δ 小到质量约束真正起作用）。违反该区间的输入本实现在构造时拒绝，
    因为 §10.1 明确把「放松该假设会**收紧**上界」留作讨论，不在此实现范围内。
    """

    q: float
    u: float
    delta: float

    def __post_init__(self) -> None:
        _check_probability("q", self.q)
        _check_probability("u", self.u)
        _check_probability("delta", self.delta)
        gap = (1.0 - self.q) - self.u
        if not (gap > 0.0):
            raise ValueError(
                f"需要非退化区 (1-q) > u，即前向模型准确率低于后盾；得到 (1-q)-u = {gap!r}"
            )
        if not (self.delta < gap):
            raise ValueError(
                f"需要 0 < δ < (1-q)-u（§6.1）；得到 δ={self.delta!r}, (1-q)-u={gap!r}"
            )

    @property
    def forward_error(self) -> float:
        """前向模型误差率 ``1 - q``。"""
        return 1.0 - self.q

    @property
    def gap(self) -> float:
        """``(1 - q) - u``，即 §6.5 反复使用的结构间隙（worked point 里为 0.35）。"""
        return self.forward_error - self.u


@dataclass(frozen=True)
class CostModel:
    """两级成本模型（§2.4，式(2)）。

    - ``c_L``：本地前向一次 forward pass 的边际成本 ``c_L = marginal cost of
      resolving a query on the forward tier``。
    - ``c_D``：一次升级（escalation）到后盾的边际成本 ``c_D = marginal cost of an
      escalation to the backstop``。

    两者同单位（operator 的 binding currency：money/energy/throughput，§2.4）。
    """

    c_L: float
    c_D: float

    def __post_init__(self) -> None:
        for name, v in (("c_L", self.c_L), ("c_D", self.c_D)):
            if v <= 0.0:
                raise ValueError(f"{name} 必须 > 0，得到 {v!r}")

    @property
    def kappa(self) -> float:
        """架构成本比 ``κ = c_L / c_D``（式(2)）。"""
        return self.c_L / self.c_D


@dataclass(frozen=True)
class OperatingPoint:
    """路由规则在 ROC 上的一个操作点 ``(f, s)``（§2.3）。

    - ``f``：误升级率 ``f = Pr(escalate | forward model correct)``。
    - ``s``：灵敏度 ``s = Pr(escalate | forward model wrong)``。

    ROC 定义要求 s ≥ f（路由不能比对角随机更差）；本节校验该约束。
    """

    f: float
    s: float

    def __post_init__(self) -> None:
        _check_probability("f", self.f)
        _check_probability("s", self.s)
        # ROC 定义要求 s ≥ f（路由不能比对角随机差）；留 1e-9 容差吸收端点处
        # Φ⁻¹ 近似带来的浮点误差（如 f→1 时 s 数值上略低于 1）。
        if self.s + 1e-9 < self.f:
            raise ValueError(f"ROC 操作点必须 s >= f，得到 (f, s) = ({self.f}, {self.s})")