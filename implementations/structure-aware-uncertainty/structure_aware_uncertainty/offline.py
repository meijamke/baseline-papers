"""End-to-end offline demo: features → train → align → route (deterministic)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from .features import FEATURE_NAMES, build_cell_stats, compute
from .predict import CombinedRisk, roc_auc
from .router import RoutingPolicy, build_routing_policy
from .structure import all_tokens, analyze
from .synthetic import (
    ScoredProgram,
    make_agent_patches,
    make_eval_patches,
    make_function_programs,
)


def features_of(program: ScoredProgram, stats) -> List[float]:
    records = analyze(program.source, program.line_entropies)
    tokens = all_tokens(program.line_entropies)
    return compute(records, tokens, stats)


@dataclass
class DemoReport:
    n_train: int
    n_features: int
    train_auc: float
    thresholds: dict
    n_eval: int
    decisions: List  # RouteDecision list (kept light: use objects)
    buggy_labels: List[int]
    cloud_share: float
    precision: float
    recall: float
    token_share: float


def _label_as_int(program: ScoredProgram) -> int:
    return 0 if program.label else 1  # 0 = correct/passing, 1 = buggy/failing


def run_demo(seed: int = 0, fraction: float = 0.25) -> DemoReport:
    # 1) function-level training (fit set builds cell_stats + predictor; a
    #    held-out slice reports an honest out-of-sample AUC)
    programs = make_function_programs(seed=seed, variants=10)
    split = (2 * len(programs)) // 3
    fit_set, held_fn = programs[:split], programs[split:]

    stats = build_cell_stats([analyze(p.source, p.line_entropies) for p in fit_set])
    train_X = [features_of(p, stats) for p in fit_set]
    train_y = [_label_as_int(p) for p in fit_set]

    predictor = CombinedRisk().fit(train_X, train_y)

    held_X = [features_of(p, stats) for p in held_fn]
    held_y = [_label_as_int(p) for p in held_fn]
    held_auc = roc_auc(held_y, predictor.predict_risk(held_X))

    # 2) unlabelled agent patches for alignment
    agent = make_agent_patches(seed=1000 + seed, variants=6)
    agent_raw_X = [features_of(p, stats) for p in agent]

    # 3) labelled evaluation patches (routing targets)
    eval_patches = make_eval_patches(seed=2000 + seed, variants=12)
    eval_X = [features_of(p, stats) for p in eval_patches]
    eval_y = [_label_as_int(p) for p in eval_patches]

    policy = build_routing_policy(predictor, train_X, agent_raw_X, fraction=fraction)
    decisions = policy.route_all(eval_X)

    # route decision metrics (synthetic labels)
    n_eval = len(eval_patches)
    n_routed = sum(1 for d in decisions if d.routed)
    buggy_routed = sum(1 for d, y in zip(decisions, eval_y) if d.routed and y == 1)
    buggy_total = sum(eval_y)
    precision = (buggy_routed / n_routed) if n_routed else 0.0
    recall = (buggy_routed / buggy_total) if buggy_total else 0.0

    routed_tokens = sum(
        sum(len(e) for e in p.line_entropies) for p, d in zip(eval_patches, decisions) if d.routed
    )
    total_tokens = sum(sum(len(e) for e in p.line_entropies) for p in eval_patches)
    token_share = routed_tokens / total_tokens if total_tokens else 0.0

    thresholds = {fraction: policy.threshold}
    for f in (0.10, 0.50):
        p = build_routing_policy(predictor, train_X, agent_raw_X, fraction=f)
        thresholds[f] = p.threshold

    return DemoReport(
        n_train=len(fit_set),
        n_features=len(FEATURE_NAMES),
        train_auc=held_auc,
        thresholds=thresholds,
        n_eval=n_eval,
        decisions=decisions,
        buggy_labels=eval_y,
        cloud_share=n_routed / n_eval if n_eval else 0.0,
        precision=precision,
        recall=recall,
        token_share=token_share,
    )


def main() -> None:
    r = run_demo(seed=0, fraction=0.25)
    print("Structure-Aware-Uncertainty 离线 demo（合成数据，确定性）")
    print("=" * 60)
    print(f"训练样本: {r.n_train}  特征维度: {r.n_features}  留出函数级 ROC-AUC: {r.train_auc:.4f}")
    print("路由阈值（风险分位数）:")
    for f, t in r.thresholds.items():
        print(f"  风险预算 {f*100:>3.0f}%  -> 阈值 {t:.4f}")
    print(f"评估 patch: {r.n_eval}")
    routed = [d for d in r.decisions if d.routed]
    print(f"25% 预算下：路由到云 {len(routed)}/{r.n_eval}（cloud-call share {r.cloud_share:.3f}）")
    print(f"  token share（云端输入 token 占比）: {r.token_share:.3f}")
    print(f"  路由精度（被路由者中确为 buggy 的占比）: {r.precision:.3f}")
    print(f"  召回 / Gap Recovery（buggy patch 被路由占比）: {r.recall:.3f}")
    print("首个路由决策示例:")
    for d in r.decisions[:5]:
        print(f"  risk={d.risk:.4f}  ->  {d.endpoint}")
    print("注：label 与熵为合成；仅验证管线/契约，不代表论文真实 benchmark 数值。")


if __name__ == "__main__":
    main()