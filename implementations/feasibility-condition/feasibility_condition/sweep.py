"""参数扫描（κ 扫描 + 信号质量扫描 → 可行区 / 边界曲线）。

纯标准库、无绘图依赖：产出的都是**数值序列**（可打印成表格、可导出 CSV），下游
绘图自便。两个主要产物对应论文 Fig 2 的两条信息：

- ``sweep_kappa``：固定 workload，沿 `κ` 轴给出三段的划分（无条件 / 条件 / 不可能）
  与两个阈值。
- ``boundary_curve``：固定 workload，沿「信号质量」轴给出 `κ* = 1 - e_q(a)` 边界，
  即 Fig 2 中把可行区与不可行区分开的那条曲线。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .condition import (
    classify,
    e_q_perfect,
    e_q_signal_free,
    kappa_ceil,
    kappa_floor,
)
from .models import Workload
from .roc import min_escalation_for_quality, signal_roc


@dataclass(frozen=True)
class KappaSweepRow:
    kappa: float
    regime: str
    floor: float
    ceil: float
    feasible_floor: bool  # 对角（最弱）信号下是否可行
    feasible_perfect: bool  # 完美（最强）信号下是否可行


def sweep_kappa(workload: Workload, kappas: Sequence[float]) -> List[KappaSweepRow]:
    """沿 `κ` 轴扫描（§6.3 / §6.5 的三段划分）。"""
    floor = kappa_floor(workload)
    ceil = kappa_ceil(workload)
    rows: List[KappaSweepRow] = []
    for k in kappas:
        regime = classify(k, workload).label
        rows.append(
            KappaSweepRow(
                kappa=k,
                regime=regime,
                floor=floor,
                ceil=ceil,
                feasible_floor=k < floor,
                feasible_perfect=k < ceil,
            )
        )
    return rows


@dataclass(frozen=True)
class BoundaryPoint:
    signal_a: float
    e_q: float
    kappa_boundary: float  # κ* = 1 - e_q(a)：该信号质量下 κ 能取到的最大值


def boundary_curve(
    workload: Workload, signal_qualities: Sequence[float], n: int = 2000
) -> List[BoundaryPoint]:
    """固定 workload，沿判别强度 ``a`` 给出边界 ``κ*(a) = 1 - e_q(a)``（Fig 2 边界）。"""
    rows: List[BoundaryPoint] = []
    for a in signal_qualities:
        e_q = min_escalation_for_quality(workload, signal_roc(a), n)
        rows.append(BoundaryPoint(signal_a=a, e_q=e_q, kappa_boundary=1.0 - e_q))
    return rows


@dataclass(frozen=True)
class FeasibleGrid:
    signal_qualities: Tuple[float, ...]
    kappas: Tuple[float, ...]
    mask: Tuple[Tuple[bool, ...], ...]  # mask[j][i] = 在 a[j], κ[i] 下是否可行

    def count_feasible(self) -> int:
        return sum(sum(row) for row in self.mask)


def feasible_grid(
    workload: Workload,
    kappas: Sequence[float],
    signal_qualities: Sequence[float],
    n: int = 2000,
) -> FeasibleGrid:
    """命题 1 在 (κ × 信号质量) 平面上的可行格点（Fig 2 的数值版）。"""
    from .condition import feasible

    mask: List[Tuple[bool, ...]] = []
    for a in signal_qualities:
        e_q = min_escalation_for_quality(workload, signal_roc(a), n)
        row = tuple(feasible(k, e_q) for k in kappas)
        mask.append(row)
    return FeasibleGrid(
        signal_qualities=tuple(signal_qualities),
        kappas=tuple(kappas),
        mask=tuple(mask),
    )


def endpoints(workload: Workload) -> Tuple[float, float, float, float]:
    """命题 1 的两个端点（对角 / 完美）的 ``e_q`` 与 ``κ*``，用于诊断打印。"""
    e_floor = e_q_signal_free(workload)
    e_perf = e_q_perfect(workload)
    return e_floor, 1.0 - e_floor, e_perf, 1.0 - e_perf


__all__ = [
    "KappaSweepRow",
    "BoundaryPoint",
    "FeasibleGrid",
    "sweep_kappa",
    "boundary_curve",
    "feasible_grid",
    "endpoints",
]