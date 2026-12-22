"""可行性条件计算器（论文 §6 核心，逐式实现）。

本模块实现 *A Feasibility Condition for Confidence-Gated Tiered LLM Inference*
（arXiv 2611.05394）§6.1–§6.4 的全部闭式量，符号与论文 Table 1 一致。每处都注明
对应的式号：

- 升级率 ``e = s(1-q) + f·q``（式(1)）
- 架构成本比 ``κ = c_L / c_D``（式(2)，这里作为输入）
- 级联成本约束 ``c_L + e·c_D < c_D ⟺ e < 1-κ``（式(3)）
- 级联误差 ``E_cascade = (1-q)(1-s) + u·e``（式(4)）
- 质量约束 ``E_cascade ≤ u + δ``（式(5)）
- 可行性条件 ``κ < 1 - e_q``（命题 1，式(6)）
- 信号无关下界 ``κ*_floor = δ / [(1-q) - u]``（推论 1，式(7)）
- 完美信号上界 ``κ*_ceil = 1 - [(1-q)-u-δ]/(1-u)``（推论 2，式(8)）
- 自一致性样本预算 ``N* = δ / (κ[(1-q)-u])``（式(9)，下界）

`e_q` 是「满足质量约束(5)的最小升级率」：推论 1/2 分别给出对角信号与完美信号下的
闭式值；一般 ROC 的 `e_q` 由 `roc.py` 扫描操作点得到（§10.1 明言中间曲线不封闭求解，
需自备 ROC 参数化）。
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import CostModel, OperatingPoint, Workload


def escalation_rate(q: float, f: float, s: float) -> float:
    """升级率 ``e = s(1-q) + f·q``（式(1)）。"""
    return s * (1.0 - q) + f * q


def point_escalation_rate(op: OperatingPoint, workload: Workload) -> float:
    """给定操作点下的升级率 ``e``（式(1)）。"""
    return escalation_rate(workload.q, op.f, op.s)


def cascade_error(q: float, u: float, f: float, s: float) -> float:
    """级联误差 ``E_cascade = (1-q)(1-s) + u·e``（式(4)，逐项展开见论文）。"""
    return (1.0 - q) * (1.0 - s) + u * escalation_rate(q, f, s)


def point_cascade_error(op: OperatingPoint, workload: Workload) -> float:
    return cascade_error(workload.q, workload.u, op.f, op.s)


def cascade_cost(cost: CostModel, e: float) -> float:
    """级联每查询成本 ``c_L + e·c_D``（§6.1，式(3) 左边）。"""
    return cost.c_L + e * cost.c_D


def cost_feasible(kappa: float, e: float) -> bool:
    """成本可行：``e < 1 - κ``（式(3)）。"""
    return e < (1.0 - kappa)


def quality_feasible(workload: Workload, e: float, f: float, s: float) -> bool:
    """质量可行：``(1-q)(1-s) + u·e ≤ u + δ``（式(5)）。"""
    return cascade_error(workload.q, workload.u, f, s) <= workload.u + workload.delta


def quality_feasible_by_error(workload: Workload, error: float) -> bool:
    """质量可行（给定已算好的级联误差）：``error ≤ u + δ``（式(5)）。"""
    return error <= workload.u + workload.delta


def e_q_signal_free(w: Workload) -> float:
    """推论 1：对角（无信息）信号的最小升级率 ``e_q = 1 - δ/[(1-q)-u]``。"""
    return 1.0 - w.delta / w.gap


def e_q_perfect(w: Workload) -> float:
    """推论 2：完美（完全判别）信号的最小升级率 ``e_q = [(1-q)-u-δ]/(1-u)``。"""
    return (w.gap - w.delta) / (1.0 - w.u)


def kappa_floor(w: Workload) -> float:
    """信号无关下界 ``κ*_floor = δ/[(1-q)-u]``（推论 1，式(7)）。

    ``κ < κ*_floor`` 时任何信号（哪怕对角随机）都可行 → 可行性无条件成立。
    """
    return w.delta / w.gap


def kappa_ceil(w: Workload) -> float:
    """完美信号上界 ``κ*_ceil = 1 - [(1-q)-u-δ]/(1-u)``（推论 2，式(8)）。

    ``κ ≥ κ*_ceil`` 时连完美判别信号都不可行 → 绝对不可能。
    """
    return 1.0 - e_q_perfect(w)


def feasibility_margin(kappa: float, e_q: float) -> float:
    """可行性裕度 ``1 - κ - e_q``（§7 反复使用）。> 0 表示可行。"""
    return 1.0 - kappa - e_q


def feasible(kappa: float, e_q: float) -> bool:
    """命题 1（式(6)）：级联存在同时满足 (3) 与 (5) 的操作点 ⟺ ``κ < 1 - e_q``。"""
    return kappa < (1.0 - e_q)


def sample_budget_floor(kappa: float, w: Workload) -> float:
    """自一致性样本预算下界 ``N* = δ / (κ[(1-q)-u])``（式(9)，= δρ/[(1-q)-u]）。"""
    return w.delta / (kappa * w.gap)


def sample_budget_ceil(kappa: float, w: Workload) -> float:
    """自一致性样本预算上极值 ``N < (1 - e_q^perfect)/κ``（§6.4）。

    下界假设样本不改善判别（悲观），上极值评估在完美信号点（乐观）。
    """
    return (1.0 - e_q_perfect(w)) / kappa


@dataclass(frozen=True)
class Regime:
    """按 `κ` 相对两个阈值分出的三段可行区（§6.3 / §6.5 的分野）。"""

    kappa: float
    floor: float
    ceil: float

    @property
    def unconditional(self) -> bool:
        """``κ < κ*_floor``：任何信号都可行。"""
        return self.kappa < self.floor

    @property
    def conditional(self) -> bool:
        """``κ*_floor ≤ κ < κ*_ceil``：取决于信号质量（e_q < 1-κ）。"""
        return self.floor <= self.kappa < self.ceil

    @property
    def impossible(self) -> bool:
        """``κ ≥ κ*_ceil``：连完美信号都不可行。"""
        return self.kappa >= self.ceil

    @property
    def label(self) -> str:
        if self.unconditional:
            return "unconditional"
        if self.conditional:
            return "conditional"
        return "impossible"


def classify(kappa: float, w: Workload) -> Regime:
    """把给定 `κ` 分到三段可行区之一（§6.3 / §6.5 的分野）。"""
    return Regime(kappa=kappa, floor=kappa_floor(w), ceil=kappa_ceil(w))


@dataclass(frozen=True)
class FeasibilityResult:
    """单个 workload × 成本模型 × 操作点 下的完整判定（命题 1 的「存在性」判定见
    `roc.min_escalation_for_quality` + `feasible`，不在此处）。

    - ``feasible``：该**操作点本身**是否同时满足成本约束(3)与质量约束(5)。
    """

    workload: Workload
    cost: CostModel
    op: OperatingPoint
    e: float
    error: float
    cost_ok: bool
    quality_ok: bool
    feasible: bool

    @property
    def kappa(self) -> float:
        return self.cost.kappa

    @property
    def margin(self) -> float:
        """该操作点的成本裕度 ``1 - κ - e``（>0 即成本可行）。"""
        return 1.0 - self.cost.kappa - self.e


def evaluate(workload: Workload, cost: CostModel, op: OperatingPoint) -> FeasibilityResult:
    """对给定操作点做一次单点判定（成本式(3) + 质量式(5)）。"""
    e = point_escalation_rate(op, workload)
    error = point_cascade_error(op, workload)
    ok_cost = cost_feasible(cost.kappa, e)
    ok_quality = quality_feasible(workload, e, op.f, op.s)
    return FeasibilityResult(
        workload=workload,
        cost=cost,
        op=op,
        e=e,
        error=error,
        cost_ok=ok_cost,
        quality_ok=ok_quality,
        feasible=ok_cost and ok_quality,
    )