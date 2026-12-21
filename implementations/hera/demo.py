"""Hera（2605.24598）离线演示。

运行：``python demo.py``（在当前目录，需 numpy）。
演示：合成环境 → 两阶段训练（IL 冷启动 + cost-aware RL）→ 用
「观测 + 候选 endpoint」接口输出每步选中的端点，并打印成功率/云调用数/延迟报告。
"""

from __future__ import annotations

import numpy as np

from hera.config import HeraConfig
from hera.environment import SyntheticEnvironment, make_tasks
from hera.train import train_hera
from hera.types import Endpoint


def main() -> None:
    config = HeraConfig(
        feature_dim=4,
        d_model=24,
        n_layers=2,
        n_heads=2,
        d_ff=48,
        max_seq_len=16,
        seed=0,
    )
    env = SyntheticEnvironment(device_capacity=0.5, feature_dim=4)
    tasks = make_tasks(np.random.default_rng(config.seed), n_tasks=12, horizon=6)

    result = train_hera(config, env, tasks, np.random.default_rng(config.seed))

    endpoints = [
        Endpoint("device-mnn", "device", cost_per_call=0.0, latency_s=0.005),
        Endpoint("cloud-api", "cloud", cost_per_call=0.006, latency_s=0.9),
    ]

    print("=== Hera 离线演示（arXiv 2605.24598）===")
    print(f"IL 损失: {result.il_loss:.5f}（样本 {result.il_dataset_size}）")
    print(f"RL 损失: {result.rl_loss:.5f}")
    print(f"最终指标: {result.final_metrics}")
    print()
    print("前 6 步路由（观测 + 候选 endpoint → 选中 endpoint）：")
    task = tasks[0]
    for t in range(task.horizon):
        obs = env.observe(task, t)
        chosen = result.router.select(obs, endpoints)
        cloud_p = result.router.proba_cloud(obs)
        print(
            f"  step {t}: difficulty={task.difficulties[t]:.2f} "
            f"p_cloud={cloud_p:.3f} -> {chosen.id} (tier={chosen.tier})"
        )


if __name__ == "__main__":
    main()