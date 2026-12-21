"""COMET-GRPO (COordinated Mode-Execution Training), offline reference.

Mirrors the training *algorithm's shape* from ``trainers/comet_grpo.py`` and
``trainers/segment_loss.py`` in the official repository, without torch / verl /
a GPU:

* **Progressive exploration** — ``alpha`` anneals the fraction of externally
  forced modes from all-forced to all-free; each query's forced/free draw is a
  deterministic per-query hash.
* **Decoupled advantage** — the trajectory-level GRPO advantage is split into an
  across-mode term ``A_mode`` (mode decision) and a within-mode term
  ``A_inner`` (every later router decision), with the identity
  ``A_mode + A_inner = A_g``.
* **Segment-wise PPO + KL + minimum-support** — the mode and worker segments are
  each reduced by their own denominators (so the ~1-unit mode decision is not
  down-weighted), PPO-clipped, regularized by KL to a frozen reference policy,
  and kept from collapsing with a minimum-support term.

The trained object is a tiny linear policy over synthetic features (see
``features.py``) — an *action-level* stand-in for the Qwen3-4B token stream.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np

from . import features
from .grammar import MODES
from .policy import ParametricPolicy, ReferenceRouterPolicy, make_rng
from .reward import combined_reward
from .structure import assemble, choose_paradigm, plan_steps
from .types import Endpoint, Mode, Observation
from .workers import C_REF

EPS = 1e-12


# --------------------------------------------------------------------------
# Progressive exploration schedule
# --------------------------------------------------------------------------

def alpha_for(batch_index: int, start_batch: int = 25, steps: int = 50) -> float:
    """Fraction of queries still forced at this batch (clamped to [0, 1])."""
    t = int(batch_index) - int(start_batch)
    return min(1.0, max(0.0, 1.0 - t / float(steps)))


def is_forced(sample_id: str, alpha: float) -> bool:
    """Deterministic per-query draw: ``sha256(sample_id)[:8] / 2**64 < alpha``."""
    if alpha >= 1.0:
        return True
    if alpha <= 0.0:
        return False
    digest = hashlib.sha256(str(sample_id).encode("utf-8")).digest()
    u = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return u < alpha


# --------------------------------------------------------------------------
# Minimum-support auxiliary loss (mode selector)
# --------------------------------------------------------------------------

def mode_marginal(scores: np.ndarray) -> np.ndarray:
    """``scores: (B, 3)`` log-probs -> per-mode batch marginal ``(3,)``."""
    per_query = _softmax(scores, axis=-1)
    return per_query.mean(axis=0)


def support_loss(scores: np.ndarray, floor: float = 0.05) -> float:
    """Penalize any mode whose batch marginal falls below ``floor``."""
    pibar = mode_marginal(scores)
    log_floor = np.log(max(floor, EPS))
    penalty = np.clip(log_floor - np.log(pibar + EPS), 0.0, None)
    return float(penalty.mean())


def _softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / (e.sum(axis=axis, keepdims=True) + EPS)


def _log_softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True) + EPS)


# --------------------------------------------------------------------------
# COMET advantage decomposition
# --------------------------------------------------------------------------

def compute_comet_advantage(
    scores: np.ndarray,
    modes: list[str],
    free_flags: np.ndarray,
    groups: list[list[int]],
    eps: float = 1e-6,
    min_std: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Split the trajectory-level GRPO advantage into A_mode and A_inner.

    ``scores``: per-rollout trajectory reward; ``groups``: lists of rollout
    indices that share a prompt.  For a free group, ``a_g = (score - mean)/std``
    is decomposed by mode::

        a_mode = (mu_mode - mean) / std
        a_inner = (score - mu_mode) / std        # identity: a_mode + a_inner = a_g

    Forced groups keep the stock ``a_g`` (no mode decomposition, since the mode
    was externally assigned).  Zero-variance groups are gated to zero.
    """
    n = len(scores)
    a_g = np.zeros(n)
    a_mode = np.zeros(n)
    a_inner = np.zeros(n)
    gated = 0
    for members in groups:
        members = [i for i in members]
        vals = np.asarray([scores[i] for i in members], dtype=float)
        mean = vals.mean()
        std = vals.std()
        if std < min_std:
            gated += 1
            continue
        denom = std + eps
        for i in members:
            a_g[i] = (scores[i] - mean) / denom
        if all(free_flags[i] for i in members):
            by_mode: dict[str, list[int]] = defaultdict(list)
            for i in members:
                by_mode[modes[i]].append(i)
            mu_m = {m: float(np.mean([scores[i] for i in idx])) for m, idx in by_mode.items()}
            for i in members:
                a_mode[i] = (mu_m[modes[i]] - mean) / denom
                a_inner[i] = (scores[i] - mu_m[modes[i]]) / denom
    return {"a_g": a_g, "a_mode": a_mode, "a_inner": a_inner, "gated_groups": gated}


# --------------------------------------------------------------------------
# PPO / KL primitives
# --------------------------------------------------------------------------

def _ppo_clip(r: float, advantage: float, clip_eps: float) -> tuple[float, float]:
    """``(surrogate, dL/dlogp)`` for one decision point under PPO clipping."""
    r = float(r)
    clipped = float(np.clip(r, 1.0 - clip_eps, 1.0 + clip_eps))
    if advantage >= 0.0:
        active_unclipped = r < 1.0 + clip_eps
    else:
        active_unclipped = r > 1.0 - clip_eps
    surrogate = -min(r * advantage, clipped * advantage)
    grad = -advantage * r if active_unclipped else 0.0
    return surrogate, grad


def _kl_grad(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """``d KL(p || q) / dz`` for ``p = softmax(z)`` and fixed ``q``.

    ``KL = sum_j p_j log(p_j / q_j)``; element-wise
    ``grad_j = p_j * ((log p_j - log q_j) - KL)``.
    """
    kl = float(np.sum(p * np.log((p + EPS) / (q + EPS))))
    return p * (np.log((p + EPS) / (q + EPS)) - kl)


# --------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------

class CometGrpoTrainer:
    """Offline COMET-GRPO fitter for a :class:`ParametricPolicy`."""

    def __init__(
        self,
        *,
        seed: int = 0,
        group_size: int = 8,
        clip_eps: float = 0.2,
        kl_coef: float = 0.01,
        support_lambda0: float = 0.002,
        support_floor: float = 0.05,
        cost_alpha: float = 0.0,
        c_ref: float = C_REF,
        lr: float = 0.05,
        start_batch: int = 0,
        anneal_steps: int = 10,
        batches: int = 30,
        update_epochs: int = 3,
        temperature: float = 1.0,
    ):
        self.seed = seed
        self.group_size = group_size
        self.clip_eps = clip_eps
        self.kl_coef = kl_coef
        self.support_lambda0 = support_lambda0
        self.support_floor = support_floor
        self.cost_alpha = cost_alpha
        self.c_ref = c_ref
        self.lr = lr
        self.start_batch = start_batch
        self.anneal_steps = anneal_steps
        self.batches = batches
        self.update_epochs = update_epochs
        self.temperature = temperature

    def fit(
        self,
        policy: ParametricPolicy,
        prompts: list[Observation],
        endpoints: tuple[Endpoint, ...],
        task_reward_fn,
        rollout_cost_fn,
    ):
        """Fit ``policy`` on synthetic rollouts; returns ``(policy, metrics)``.

        ``task_reward_fn(obs, decision) -> int`` and
        ``rollout_cost_fn(obs, decision) -> float`` are the offline stand-ins
        for the real scorer and cost model.
        """
        rng = make_rng(self.seed)
        ref = policy.clone()
        metrics: list[dict] = []
        endpoint_ids = [ep.id for ep in endpoints]

        for batch in range(self.batches):
            alpha = alpha_for(batch, self.start_batch, self.anneal_steps)

            # 1) roll out one GRPO group per prompt -----------------------
            rollouts = self._rollout(
                policy, prompts, endpoints, task_reward_fn, rollout_cost_fn,
                rng, batch, alpha,
            )
            groups = [
                [i for i, r in enumerate(rollouts) if r["prompt_idx"] == p]
                for p in range(len(prompts))
            ]
            scores = np.array([r["reward"] for r in rollouts])
            modes = [r["mode"] for r in rollouts]
            free = np.array([r["free"] for r in rollouts], dtype=bool)

            adv = compute_comet_advantage(scores, modes, free, groups)
            # Per-step worker advantage: A_inner for free rows, A_g for forced.
            worker_adv = np.where(free, adv["a_inner"], adv["a_g"])

            batch_loss = self._update(
                policy, ref, rollouts, endpoints, endpoint_ids,
                adv["a_mode"], worker_adv, alpha,
            )
            metrics.append(
                {
                    "batch": batch,
                    "alpha": alpha,
                    "mean_reward": float(scores.mean()),
                    "loss": batch_loss,
                    "gated_groups": adv["gated_groups"],
                }
            )
        return policy, metrics

    # -- rollout -----------------------------------------------------------
    def _rollout(
        self, policy, prompts, endpoints, task_reward_fn, rollout_cost_fn,
        rng, batch, alpha,
    ) -> list[dict]:
        rollouts: list[dict] = []
        for p_idx, obs in enumerate(prompts):
            for g in range(self.group_size):
                sample_id = f"{p_idx}-{g}"
                forced = is_forced(sample_id, alpha)
                if forced:
                    mode = ReferenceRouterPolicy().select_mode(obs, endpoints)
                    free = False
                else:
                    mode = policy.sample_mode(obs, endpoints, rng, self.temperature)
                    free = True
                paradigm = choose_paradigm(obs.question) if mode is Mode.AGENTIC else None
                skeleton = plan_steps(mode, paradigm, obs.question)
                sub_queries = tuple(sk.query for sk in skeleton)
                workers = policy.sample_workers(
                    sub_queries, obs.history, endpoints, rng, self.temperature
                )
                decision = assemble(obs, mode, paradigm, workers)
                r_task = task_reward_fn(obs, decision)
                cost = rollout_cost_fn(obs, decision)
                reward = combined_reward(r_task, cost, self.cost_alpha)
                rollouts.append(
                    {
                        "prompt_idx": p_idx,
                        "obs": obs,
                        "mode": mode.value,
                        "free": free,
                        "sub_queries": sub_queries,
                        "workers": workers,
                        "decision": decision,
                        "reward": reward,
                        "r_task": r_task,
                        "cost": cost,
                        "old_logp_mode": policy.log_prob_mode(obs, endpoints, mode),
                        "old_logp_workers": policy.log_prob_workers(
                            sub_queries, obs.history, endpoints, workers
                        ),
                    }
                )
        return rollouts

    # -- update ------------------------------------------------------------
    def _update(
        self, policy, ref, rollouts, endpoints, endpoint_ids,
        a_mode, worker_adv, alpha,
    ) -> float:
        W_mode, b_mode, w_worker = policy.get_params()

        for _ in range(self.update_epochs):
            # Mode head forward (unique prompts) --------------------------
            unique_prompts = sorted({r["prompt_idx"] for r in rollouts})
            phi_mode_by_prompt = {}
            for p in unique_prompts:
                obs = next(r["obs"] for r in rollouts if r["prompt_idx"] == p)
                phi_mode_by_prompt[p] = features.mode_features(obs, endpoints)

            gW_mode = np.zeros_like(W_mode)
            gb_mode = np.zeros_like(b_mode)
            gw_worker = np.zeros_like(w_worker)
            loss_total = 0.0

            # -- mode PPO loss (free rollouts) ---------------------------
            free_idxs = [i for i, r in enumerate(rollouts) if r["free"]]
            for i in free_idxs:
                r = rollouts[i]
                phi = phi_mode_by_prompt[r["prompt_idx"]]
                z = W_mode @ phi + b_mode
                p = _softmax(z)
                idx = MODES.index(r["mode"])
                logp_new = float(np.log(p[idx] + EPS))
                ratio = np.exp(logp_new - r["old_logp_mode"])
                surrogate, g_scalar = _ppo_clip(ratio, a_mode[i], self.clip_eps)
                loss_total += surrogate / max(len(free_idxs), 1)
                gz = g_scalar * (_onehot(idx, 3) - p)
                gW_mode += np.outer(gz, phi) / max(len(free_idxs), 1)
                gb_mode += gz / max(len(free_idxs), 1)

            # -- worker PPO loss (all rollouts) --------------------------
            n_worker_points = sum(len(r["workers"]) for r in rollouts)
            for i, r in enumerate(rollouts):
                adv_w = worker_adv[i]
                for s, wid in enumerate(r["workers"]):
                    z = np.array(
                        [float(w_worker @ features.worker_features(
                            Observation(r["sub_queries"][s], r["obs"].history), ep
                        )) for ep in endpoints]
                    )
                    p = _softmax(z)
                    idx = endpoint_ids.index(wid)
                    logp_new = float(np.log(p[idx] + EPS))
                    ratio = np.exp(logp_new - r["old_logp_workers"][s])
                    surrogate, g_scalar = _ppo_clip(ratio, adv_w, self.clip_eps)
                    loss_total += surrogate / max(n_worker_points, 1)
                    gz = g_scalar * (_onehot(idx, len(endpoints)) - p)
                    for k in range(len(endpoints)):
                        gw_worker += gz[k] * features.worker_features(
                            Observation(r["sub_queries"][s], r["obs"].history), endpoints[k]
                        ) / max(n_worker_points, 1)

            # -- KL to reference policy -----------------------------------
            for p in unique_prompts:
                z = W_mode @ phi_mode_by_prompt[p] + b_mode
                pnew = _softmax(z)
                zref = ref.W_mode @ phi_mode_by_prompt[p] + ref.b_mode
                pref = _softmax(zref)
                gz = _kl_grad(pnew, pref) * self.kl_coef
                loss_total += self.kl_coef * _kl(pnew, pref) / len(unique_prompts)
                gW_mode += np.outer(gz, phi_mode_by_prompt[p]) / len(unique_prompts)
                gb_mode += gz / len(unique_prompts)

            # -- minimum-support loss --------------------------------------
            lam = self.support_lambda0 * max(0.0, alpha)
            if lam > 0.0:
                S = np.stack(
                    [_log_softmax(W_mode @ phi_mode_by_prompt[p] + b_mode) for p in unique_prompts]
                )
                sup = support_loss(S, self.support_floor)
                loss_total += lam * sup
                gS = support_loss_grad(S, self.support_floor)
                for k, p in enumerate(unique_prompts):
                    z = W_mode @ phi_mode_by_prompt[p] + b_mode
                    pz = _softmax(z)
                    gz = gS[k] - pz * gS[k].sum()  # log-softmax backward
                    gW_mode += lam * np.outer(gz, phi_mode_by_prompt[p])
                    gb_mode += lam * gz

            # -- SGD step --------------------------------------------------
            W_mode = W_mode - self.lr * gW_mode
            b_mode = b_mode - self.lr * gb_mode
            w_worker = w_worker - self.lr * gw_worker

        policy.set_params(W_mode, b_mode, w_worker)
        return loss_total


def _onehot(idx: int, n: int) -> np.ndarray:
    v = np.zeros(n)
    v[idx] = 1.0
    return v


def _kl(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(p * np.log((p + EPS) / (q + EPS))))


def support_loss_grad(scores: np.ndarray, floor: float = 0.05) -> np.ndarray:
    """Gradient of :func:`support_loss` w.r.t. the ``(B, 3)`` log-prob matrix.

    ``d penalty / d S[q, m]`` summed over the clamped modes; ``S`` are per-query
    log-probs, ``pibar = mean_q softmax(S_q)``.
    """
    B, n_modes = scores.shape
    per_query = _softmax(scores, axis=-1)
    pibar = per_query.mean(axis=0)
    log_floor = np.log(max(floor, EPS))
    t = log_floor - np.log(pibar + EPS)
    h = (t > 0.0).astype(float)
    # d penalty / d pibar_m = -h_m / pibar_m / n_modes
    d_pen_d_pibar = -h / (pibar + EPS) / n_modes
    # d pibar_m / d S[q,j] = (1/B) * softmax_m(S_q) * (delta_mj - softmax_j(S_q))
    gS = np.zeros_like(scores)
    for q in range(B):
        for j in range(n_modes):
            for m in range(n_modes):
                dp = per_query[q, m] * ((1.0 if m == j else 0.0) - per_query[q, j]) / B
                gS[q, j] += d_pen_d_pibar[m] * dp
    return gS