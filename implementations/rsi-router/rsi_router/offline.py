"""端到端离线 demo：合成轨迹 → G 轮四阶段演化 → 帕累托种群 → 推理路由。"""

from __future__ import annotations

from typing import Dict, List

from . import models
from .evolution import evolve_router
from .router import RuleBasedSubtaskPredictor, route
from .synthetic import make_default_endpoints, make_synthetic_datasets


def run_demo(seed: int = 0, g: int = 6, n: int = 4) -> dict:
    """跑完整流程，返回可打印的摘要（确定性，固定种子可复现）。"""
    mining, validation = make_synthetic_datasets(seed=seed)
    result = evolve_router(mining, validation, g=g, n=n, seed=seed)

    predictor = RuleBasedSubtaskPredictor()
    endpoints = make_default_endpoints()
    knowledge = result.knowledge

    decisions = []
    for traj in validation[:2]:
        texts = [s.text for s in traj.steps]
        for i in range(len(texts)):
            history = texts[max(0, i - models.HISTORY_STEPS + 1) : i + 1]
            d = route(history, knowledge, predictor, endpoints)
            decisions.append((d.subtask, d.model, d.endpoint.name, round(d.confidence, 4)))

    return {
        "rounds": len(result.rounds),
        "front": [
            {
                "name": s.strategy.name,
                "quality": round(s.quality, 4),
                "cost_usd": round(s.cost_usd, 6),
            }
            for s in result.front
        ],
        "best": {
            "name": result.best.strategy.name,
            "quality": round(result.best.quality, 4),
            "cost_usd": round(result.best.cost_usd, 6),
        },
        "negative_count": len(result.negative),
        "skills": [f"{sk.subtask}/{sk.model}" for sk in knowledge.skills],
        "decisions": decisions,
    }


def main() -> None:
    """命令行演示。"""
    out = run_demo()
    print("RSI-Router 离线 demo（合成轨迹 + 规则式演化；无 GPU / 网络 / 真实 LLM）。")
    print(f"演化 {out['rounds']} 轮，帕累托前沿 {len(out['front'])} 条，负例 {out['negative_count']} 条。")
    print("\n帕累托前沿（quality × cost_usd）：")
    for s in out["front"]:
        print(f"  {s['name']:<14} quality={s['quality']:.4f}  cost_usd={s['cost_usd']:.6f}")
    b = out["best"]
    print(f"\n选中 router：{b['name']}（quality={b['quality']:.4f}, cost_usd={b['cost_usd']:.6f}）")
    print(f"模型专属 skill：{', '.join(out['skills']) or '(无)'}")
    print("\n推理路由决策（subtask / model / endpoint / confidence）：")
    for subtask, model, endpoint, conf in out["decisions"]:
        print(f"  {subtask:<14} {model:<6} {endpoint:<10} {conf:.4f}")


if __name__ == "__main__":
    main()