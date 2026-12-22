"""合成验证（把抽象 ROC 落回具体的「置信门控阈值路由」数据）。

论文 §2.3 把路由抽象为二元检验（ROC 操作点 `(f,s)`）；本模块用经典**双正态信号模型**
生成合成查询，把 ROC 与「阈值路由」用同一份数据串起来，供合成验证：

- 每查询一个置信分数 `score` 与一个「前向模型是否正确」的标签 `correct`；
- `correct` 的先验概率为前向准确率 `q`；`score` 条件分布为
  ``correct ~ N(a, 1)``、``wrong ~ N(0, 1)``，`a` 即判别强度（`a=0` 退化为对角、
  `a` 越大越能区分正误）；
- 阈值 `θ` 上的门控规则「`score < θ` → 升级（escalate），否则本地解决」扫出操作点
  ``f = Pr(escalate|correct)``、``s = Pr(escalate|wrong)``，恰为 `BinormalROC(a, 1)`
  （§10.1 点名的参数化）。

于是 `roc.py` 的抽象曲线与这里的阈值路由在数值上互相对齐（`tests/test_synthetic.py`
 用经验操作点复现双正态 ROC 并校验命题 1 的暴力阈值扫描与闭式判定一致）。
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .condition import cascade_error, escalation_rate


@dataclass(frozen=True)
class SyntheticQuery:
    """一条合成查询：置信分数 + 前向模型是否正确。"""

    score: float
    correct: bool


@dataclass(frozen=True)
class EmpiricalPoint:
    """经验操作点（原始测量值 ``(f, s)``，**不做** s ≥ f 校验）。

    与 :class:`feasibility_condition.models.OperatingPoint` 的区别：后者是抽象 ROC
    上的点（数学上必然 s ≥ f，故强校验）；而这里的 ``f``/``s`` 是从有限合成样本
    统计出来的经验比例，在无信息信号（a=0）下会因采样噪声略低于对角，属正常现象，
    不应报错。
    """

    f: float
    s: float


def make_synthetic_queries(
    q: float = 0.6, a: float = 1.0, n: int = 20000, seed: int = 0
) -> Tuple[SyntheticQuery, ...]:
    """生成 `n` 条合成查询（双正态信号，种子可复现）。

    - `q`：前向准确率（correct 的先验概率）。
    - `a`：判别强度（correct 的分数均值偏移）。
    """
    rng = random.Random(seed)
    queries: List[SyntheticQuery] = []
    for _ in range(n):
        correct = rng.random() < q
        mu = a if correct else 0.0
        queries.append(SyntheticQuery(score=rng.gauss(mu, 1.0), correct=correct))
    return tuple(queries)


def route_score(score: float, threshold: float) -> str:
    """阈值路由：`score < θ` → 升级（escalate），否则本地解决（resolve）。"""
    return "escalate" if score < threshold else "resolve"


def empirical_operating_point(
    queries: Sequence[SyntheticQuery], threshold: float
) -> EmpiricalPoint:
    """在阈值 `θ` 下统计经验操作点 ``(f, s)``。

    - `f = Pr(escalate | correct)`：正确却升级的占比。
    - `s = Pr(escalate | wrong)`：错误且升级（正确抓到错误）的占比。
    """
    n_correct = sum(1 for x in queries if x.correct)
    n_wrong = len(queries) - n_correct
    if n_correct == 0 or n_wrong == 0:
        raise ValueError("合成查询里正/误两类都必须非空")
    f = sum(1 for x in queries if x.correct and x.score < threshold) / n_correct
    s = sum(1 for x in queries if (not x.correct) and x.score < threshold) / n_wrong
    return EmpiricalPoint(f=f, s=s)


@dataclass(frozen=True)
class ThresholdSweepRow:
    threshold: float
    op: EmpiricalPoint
    e: float
    error: float


def sweep_thresholds(
    queries: Sequence[SyntheticQuery],
    workload,
    thresholds: Sequence[float],
) -> List[ThresholdSweepRow]:
    """沿阈值 `θ` 扫描经验操作点，算出每个点的 `e`（式(1)）与级联误差（式(4)）。"""
    rows: List[ThresholdSweepRow] = []
    for th in thresholds:
        op = empirical_operating_point(queries, th)
        e = escalation_rate(workload.q, op.f, op.s)
        error = cascade_error(workload.q, workload.u, op.f, op.s)
        rows.append(ThresholdSweepRow(threshold=th, op=op, e=e, error=error))
    return rows


def brute_force_min_escalation(
    queries: Sequence[SyntheticQuery], workload, thresholds: Sequence[float]
) -> float:
    """暴力扫描阈值，返回满足质量约束(5)的**最小经验升级率** ``e_q``。

    这是 `roc.min_escalation_for_quality` 的经验对照：一边是抽象 ROC 曲线扫描，
    一边是同一信号模型下的合成查询阈值扫描，二者应一致（`test_synthetic.py` 校验）。
    """
    from .condition import quality_feasible_by_error

    best: float | None = None
    for row in sweep_thresholds(queries, workload, thresholds):
        if quality_feasible_by_error(workload, row.error):
            if best is None or row.e < best:
                best = row.e
    if best is None:
        raise ValueError("合成阈值扫描中无满足质量约束的操作点")
    return best


__all__ = [
    "SyntheticQuery",
    "EmpiricalPoint",
    "ThresholdSweepRow",
    "make_synthetic_queries",
    "route_score",
    "empirical_operating_point",
    "sweep_thresholds",
    "brute_force_min_escalation",
]