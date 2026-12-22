"""端到端离线 demo（worked point 复现 + κ 扫描 + 边界曲线 + 三层拓扑）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from .condition import (
    classify,
    e_q_perfect,
    e_q_signal_free,
    kappa_ceil,
    kappa_floor,
    sample_budget_ceil,
    sample_budget_floor,
)
from .models import Workload
from .roc import BinormalROC, DiagonalROC, PerfectROC, min_escalation_for_quality
from .sweep import boundary_curve, endpoints, sweep_kappa
from .topology import TierTopology, make_default_topology


@dataclass(frozen=True)
class DemoResult:
    """demo 的一次运行结果（固定种子即完全确定），供测试断言。"""

    floor: float
    ceil: float
    e_q_floor: float
    e_q_perfect: float
    n_star_floor: float
    n_star_upper: float
    kappa_regimes: Tuple[Tuple[float, str], ...]
    boundary: Tuple[Tuple[float, float], ...]  # (a, κ*(a))
    chain_verdicts: Tuple[Tuple[str, bool], ...]  # (tier 名, 是否可行) @对角信号

    def __post_init__(self) -> None:
        # DemoResult frozen 但 tuple 字段构造即定值，无需额外校验。
        pass


def run_demo(workload: Workload | None = None) -> DemoResult:
    """离线复现论文 §6.5 worked point + §6.3 三段划分 + Fig 2 边界 + 三层拓扑判定。"""
    w = workload or Workload(q=0.6, u=0.05, delta=0.02)

    floor = kappa_floor(w)
    ceil = kappa_ceil(w)
    e_floor = e_q_signal_free(w)
    e_perf = e_q_perfect(w)

    # ρ = 1/κ；worked point 用 ρ=30（§6.4）。
    kappa_30 = 1.0 / 30.0
    n_lo = sample_budget_floor(kappa_30, w)
    n_hi = sample_budget_ceil(kappa_30, w)

    kappa_scan = [0.01, 0.03, 0.057, 0.15, 0.4, 0.65, 0.8]
    regimes = tuple((k, classify(k, w).label) for k in kappa_scan)

    signal_scan = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    boundary = tuple((p.signal_a, p.kappa_boundary) for p in boundary_curve(w, signal_scan))

    topo = make_default_topology()
    chain_verdicts = tuple(
        (v.tier.name, v.feasible) for v in topo.chain_feasibility(DiagonalROC())
    )

    return DemoResult(
        floor=floor,
        ceil=ceil,
        e_q_floor=e_floor,
        e_q_perfect=e_perf,
        n_star_floor=n_lo,
        n_star_upper=n_hi,
        kappa_regimes=regimes,
        boundary=boundary,
        chain_verdicts=chain_verdicts,
    )


def _fmt_table(r: DemoResult) -> str:
    lines: List[str] = []
    lines.append(f"worked point q=0.6, u=0.05, δ=0.02：")
    lines.append(f"  κ*_floor = δ/[(1-q)-u] = {r.floor:.4f}（≈ 0.057，§6.5）")
    lines.append(f"  κ*_ceil  = 1 - [(1-q)-u-δ]/(1-u) = {r.ceil:.4f}（≈ 0.65，§6.5）")
    lines.append(f"  对角信号 e_q = {r.e_q_floor:.4f}（≈ 0.94，§6.3）")
    lines.append(f"  完美信号 e_q = {r.e_q_perfect:.4f}")
    lines.append(f"  样本预算（ρ=30）：下界 N* = {r.n_star_floor:.2f}（≈ 1.7），"
                 f"上极值 N < {r.n_star_upper:.2f}（≈ 19.6，§6.4）")
    lines.append("")
    lines.append("κ 轴三段划分（§6.3）：")
    for k, label in r.kappa_regimes:
        lines.append(f"  κ={k:<5} → {label}")
    lines.append("")
    lines.append("边界曲线 κ*(a) = 1 - e_q(a)（Fig 2，a=判别强度）：")
    for a, kb in r.boundary:
        lines.append(f"  a={a:<4} → κ*={kb:.4f}")
    lines.append("")
    lines.append("三层拓扑（local/edge/regional → datacenter），对角信号下逐 seam 判定：")
    for name, ok in r.chain_verdicts:
        lines.append(f"  {name:<9} → {'feasible' if ok else 'infeasible'}")
    return "\n".join(lines)


def main() -> None:
    print(_fmt_table(run_demo()))


if __name__ == "__main__":
    main()