"""两阶段离线训练编排：IL 冷启动（Eq.6）→ cost-aware RL（Eq.11）。

训练是「诱导 step 级分类目标」的监督式更新，而非策略梯度（论文 §5.2 脚注 1 明确）：
阶段二把轨迹回报与云成本转成 ε 偏好标签，再用 BCE + IL 正则（β||φ-φ_IL||²）更新路由。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import HeraConfig
from .encode import DefaultStateEncoder
from .environment import SyntheticEnvironment, SyntheticTask
from .il import bce_loss_grad, build_il_dataset
from .model import HeraModel
from .rl import build_rl_dataset, rollout_trajectories
from .router import HeraRouter
from .types import Observation


def _seq(encoder: DefaultStateEncoder, obs: Observation) -> np.ndarray:
    rows = [np.asarray(encoder.encode(h), dtype=np.float64) for h in obs.history]
    rows.append(np.asarray(encoder.encode(obs), dtype=np.float64))
    return np.stack(rows, axis=0)


def train_classifier(
    model: HeraModel,
    encoder: DefaultStateEncoder,
    samples: Sequence[Tuple[Observation, int]],
    epochs: int,
    lr: float,
    rng: np.random.Generator,
    phi_il_vec: np.ndarray | None = None,
    beta: float = 0.0,
) -> float:
    """对 (obs, y) 二分类样本做 SGD；beta>0 时加 L2 正则拉向 phi_il（Eq.11）。"""
    n = len(samples)
    if n == 0:
        return 0.0
    idx = np.arange(n)
    final_loss = 0.0
    for _ in range(epochs):
        rng.shuffle(idx)
        model.zero_grad()
        total_loss = 0.0
        for i in idx:
            obs, y = samples[i]
            logit = model.training_forward(_seq(encoder, obs))
            loss_i, g_i = bce_loss_grad(logit, y)
            model.backward(g_i)  # 累积 sum 形式梯度
            total_loss += loss_i
        grad_vec = model.vec_grads() / n
        param_vec = model.vec_params()
        loss = total_loss / n
        if phi_il_vec is not None and beta > 0:
            diff = param_vec - phi_il_vec
            loss += beta * float(np.sum(diff * diff))
            grad_vec = grad_vec + 2.0 * beta * diff
        model.set_params(param_vec - lr * grad_vec)
        final_loss = float(loss)
    return final_loss


def evaluate_policy(
    router: HeraRouter,
    env: SyntheticEnvironment,
    tasks: Sequence[SyntheticTask],
) -> Dict[str, float]:
    """用当前确定性策略（argmax 决策）跑一遍，回报成功率与平均云调用数。"""
    success = 0.0
    clouds = 0
    total_steps = 0
    for task in tasks:
        decisions = []
        for t in range(task.horizon):
            obs = env.observe(task, t)
            decisions.append(router.decide(obs))
        tau = env.run_trajectory(task, decisions)
        success += tau.return_
        clouds += sum(1 for d in decisions if d == 1)
        total_steps += task.horizon
    return {
        "success_rate": success / max(1, len(tasks)),
        "cloud_calls": float(clouds),
        "cloud_ratio": clouds / max(1, total_steps),
    }


@dataclass
class TrainResult:
    router: HeraRouter
    model: HeraModel
    il_loss: float
    il_dataset_size: int
    rl_loss: float
    final_metrics: Dict[str, float]


def train_hera(
    config: HeraConfig,
    env: SyntheticEnvironment,
    tasks: Sequence[SyntheticTask],
    rng: np.random.Generator,
) -> TrainResult:
    """执行两阶段离线训练，返回训练好的路由与指标。"""
    encoder = DefaultStateEncoder(config.feature_dim)
    model = HeraModel(
        feature_dim=config.feature_dim,
        d_model=config.d_model,
        n_layers=config.n_layers,
        n_heads=config.n_heads,
        d_ff=config.d_ff,
        max_seq_len=config.max_seq_len,
        rng=rng,
    )
    router = HeraRouter(model, encoder)

    # ---- 阶段一：IL 冷启动 ----
    il_dataset = build_il_dataset(tasks, env, config.delta)
    il_loss = train_classifier(
        model, encoder, il_dataset, config.il_epochs, config.il_lr, rng
    )
    phi_il_vec = model.vec_params().copy()

    # ---- 阶段二：cost-aware RL（每轮对全部任务 rollout → 聚合 D_RL → BCE+IL 正则更新）----
    rl_loss = 0.0
    for _ in range(config.rl_iterations):
        rl_dataset: List[Tuple[Observation, int]] = []
        for task in tasks:
            trajs = rollout_trajectories(
                env, task, router, config.n_rollouts, config.temperature, rng
            )
            rl_dataset.extend(build_rl_dataset(trajs, config.epsilon))
        if rl_dataset:
            rl_loss = train_classifier(
                model, encoder, rl_dataset, config.rl_epochs, config.rl_lr, rng,
                phi_il_vec=phi_il_vec, beta=config.beta,
            )

    metrics = evaluate_policy(router, env, tasks)
    return TrainResult(
        router=router,
        model=model,
        il_loss=il_loss,
        il_dataset_size=len(il_dataset),
        rl_loss=rl_loss,
        final_metrics=metrics,
    )