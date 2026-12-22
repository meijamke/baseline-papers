"""ROC 操作点模型与参数扫描（§2.3 / §6.2 / §10.1）。

论文把路由规则抽象为「二元检验」：误升级率 ``f = Pr(escalate|correct)`` 与灵敏度
``s = Pr(escalate|wrong)``，二者落在一条 ROC 上。§6.2 只对**对角（无信息）**与
**完美（完全判别）**两种极端给了 `e_q` 的闭式值（推论 1/2）；一般 ROC 的中间曲线
「defined operationally」，其精确形状取决于 ROC 参数化（§10.1 明言不 commit）。本
模块提供三种参数化并把 `e_q` 定义为「扫描操作点后满足质量约束(5)的最小升级率」，
从而把命题 1 推广到任意 ROC。

- :class:`DiagonalROC`：对角随机 ``s = f``（无信息）。
- :class:`PerfectROC`：完美判别，可在 ``f = 0`` 处任意设 ``s ∈ [0,1]``。
- :class:`BinormalROC`：经典双正态 ROC ``s = Φ(a + b·Φ⁻¹(f))``（§10.1 点名的例子），
  参数 ``a`` 控制判别强度：``a = 0`` 退化为对角，``a`` 越大越接近完美。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

from .condition import escalation_rate, quality_feasible
from .models import OperatingPoint, Workload


def phi(x: float) -> float:
    """标准正态 CDF ``Φ(x) = ½(1 + erf(x/√2))``。"""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def phi_inv(p: float) -> float:
    """标准正态分位函数 ``Φ⁻¹(p)``（二分求根，纯标准库）。

    仅用于把 f ∈ (0,1) 映回双正态 ROC 的阈值轴；端点在调用方裁剪。
    """
    if p <= 0.0:
        return -1e6
    if p >= 1.0:
        return 1e6
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class ROC:
    """ROC 曲线的抽象接口：把阈值扫描成操作点序列（按 f 单调降序，覆盖整个曲线）。"""

    def sweep(self, n: int = 400) -> List[OperatingPoint]:
        raise NotImplementedError


@dataclass(frozen=True)
class DiagonalROC(ROC):
    """对角（无信息）信号：``s = f``（§2.3 对角、推论 1）。"""

    def sweep(self, n: int = 400) -> List[OperatingPoint]:
        n = max(2, n)
        pts: List[OperatingPoint] = []
        # f 从 1 → 0，覆盖整条对角；含端点 f=1(s=1) 与 f=0(s=0)。
        for i in range(n):
            f = 1.0 - i / (n - 1)
            pts.append(OperatingPoint(f=f, s=f))
        return pts


@dataclass(frozen=True)
class PerfectROC(ROC):
    """完美（完全判别）信号：``f = 0``，灵敏度 ``s`` 在 [0,1] 自由扫（推论 2）。"""

    def sweep(self, n: int = 400) -> List[OperatingPoint]:
        n = max(2, n)
        pts: List[OperatingPoint] = []
        for i in range(n):
            s = 1.0 - i / (n - 1)  # s 从 1 → 0
            pts.append(OperatingPoint(f=0.0, s=s))
        return pts


@dataclass(frozen=True)
class BinormalROC(ROC):
    """双正态 ROC：``s = Φ(a + b·Φ⁻¹(f))``（§10.1 例子）。

    - ``a``：截距（判别强度）。``a=0`` 退化为对角；``a→∞`` 逼近完美。
    - ``b``：斜率（方差不均等度）。默认 ``1``（等方差单参数族）。
    """

    a: float = 0.0
    b: float = 1.0

    def __post_init__(self) -> None:
        if self.b <= 0.0:
            raise ValueError(f"b 必须 > 0，得到 {self.b!r}")

    def sensitivity(self, f: float) -> float:
        f = min(max(f, 1e-12), 1.0 - 1e-12)
        return phi(self.a + self.b * phi_inv(f))

    def sweep(self, n: int = 400) -> List[OperatingPoint]:
        n = max(2, n)
        pts: List[OperatingPoint] = []
        for i in range(n):
            f = 1.0 - i / (n - 1)
            # 端点裁剪避免 phi_inv 边界发散。
            ff = min(max(f, 1e-9), 1.0 - 1e-9)
            pts.append(OperatingPoint(f=f, s=self.sensitivity(ff)))
        return pts


def min_escalation_for_quality(
    workload: Workload, roc: ROC, n: int = 2000
) -> float:
    """扫描 ROC 操作点，返回满足质量约束(5)的**最小升级率** ``e_q``。

    即「命题 1 的 `e_q`」：对每个操作点算 ``e = s(1-q)+f·q`` 与级联误差，在所有
    质量可行的操作点里取最小 ``e``。对角/完美信号分别复现推论 1/2 的闭式值
    （`tests/test_roc.py` 校验）。
    """
    best: float | None = None
    for op in roc.sweep(n):
        e = escalation_rate(workload.q, op.f, op.s)
        if quality_feasible(workload, e, op.f, op.s):
            if best is None or e < best:
                best = e
    if best is None:
        # 退化：无任何操作点满足质量约束 → 完美信号也救不回来（δ 过小）。
        raise ValueError("无操作点满足质量约束：δ 过小或 workload 越界")
    return best


def feasible_operating_points(
    workload: Workload, kappa: float, roc: ROC, n: int = 2000
) -> List[OperatingPoint]:
    """返回同时满足成本(3)与质量(5)的操作点（命题 1 的「存在性」集合）。"""
    from .condition import cost_feasible

    out: List[OperatingPoint] = []
    for op in roc.sweep(n):
        e = escalation_rate(workload.q, op.f, op.s)
        if cost_feasible(kappa, e) and quality_feasible(workload, e, op.f, op.s):
            out.append(op)
    return out


def signal_roc(a: float) -> ROC:
    """由单一判别强度参数 ``a`` 构造 ROC（``a=0`` 对角，``a`` 大 → 近完美）。"""
    return DiagonalROC() if a <= 0.0 else BinormalROC(a=a, b=1.0)


def feasible_under_signal(
    workload: Workload, kappa: float, a: float, n: int = 2000
) -> bool:
    """命题 1 在判别强度 ``a`` 的 ROC 下的判定：``κ < 1 - e_q(a)``。"""
    from .condition import feasible

    e_q = min_escalation_for_quality(workload, signal_roc(a), n)
    return feasible(kappa, e_q)


__all__ = [
    "phi",
    "phi_inv",
    "ROC",
    "DiagonalROC",
    "PerfectROC",
    "BinormalROC",
    "min_escalation_for_quality",
    "feasible_operating_points",
    "signal_roc",
    "feasible_under_signal",
]