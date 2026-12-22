"""Pro-Router 输入/输出契约（逐行移植自官方 `prorouter`，Apache-2.0）。

本模块**不包含导出的学得 verifier（67,329 参数的 2 层 transformer）**——那部分通过
`adapter.py` 委托给官方 ``prorouter`` 包。这里只移植「契约」所需的两块纯 NumPy 逻辑：

1. ``prorouter/features.py``——把 per-token log-probs 变成 verifier 的 ``[T, 4]`` 输入；
2. ``prorouter/calibrate.py``——ship-or-escalate 阈值选择与 AUROC / ship-rate 报告。

移植目的是让契约在**离线、无 GPU、无官方依赖**时也可被 pytest 确定性验证，并在官方包
存在时做逐位对拍（见 ``tests/test_adapter.py``）。这两块是「输入预处理 + 阈值拣选」的
管线件，不是 verifier 算法本体。

官方源（供逐行核对）：
- https://github.com/xinyuangui2/pro-router/blob/main/prorouter/features.py
- https://github.com/xinyuangui2/pro-router/blob/main/prorouter/calibrate.py
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np

# ---- 特征契约 ---------------------------------------------------------------

N_FEATURES = 4
FEATURE_NAMES = ("chosen_logprob", "max_prob", "neg_entropy", "position_frac")
TOP_LOGPROBS = 20

TIER_SMALL = "small"
TIER_LARGE = "large"
TIERS = (TIER_SMALL, TIER_LARGE)


def from_token_logprobs(
    chosen: Sequence[float], top: Sequence[Iterable[float]]
) -> np.ndarray:
    """从原始 log-probs 构造 ``[T, 4]`` 特征数组（与官方 ``prorouter.features`` 一致）。

    ``chosen[t]`` 是第 ``t`` 步真正生成 token 的 log-prob；``top[t]`` 是该步 top-k
    候选的 log-probs。若 chosen token 不在 top-k 中则补入（vLLM 行为）。
    """
    n = len(chosen)
    rows = np.zeros((n, N_FEATURES), dtype=np.float32)
    for t, (c, alts) in enumerate(zip(chosen, top)):
        lps = [float(a) for a in alts]
        c = float(c)
        if not lps or c < min(lps) - 1e-9:
            lps.append(c)
        probs = [math.exp(lp) for lp in lps]
        z = sum(probs)
        ent = 0.0
        if z > 0 and len(probs) > 1:
            ent = -sum((p / z) * math.log(p / z) for p in probs if p > 0)
        rows[t] = (c, max(probs), -ent, (t + 1) / n)
    return rows


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def from_openai(response_or_logprobs: Any) -> np.ndarray:
    """从 OpenAI 风格响应（或其一层的 logprobs 字段）构造特征（与官方一致）。

    接受 chat completion / legacy completion / 单个 choice / logprobs 字段本身，
    SDK 对象或普通 dict 皆可。chat 格式要求的 ``logprobs.content[].top_logprobs``
    在官方 README 中约定 ``top_logprobs=20``。
    """
    obj = response_or_logprobs
    choices = _get(obj, "choices")
    if choices:
        obj = choices[0]
    inner = _get(obj, "logprobs")
    if inner is not None:
        obj = inner

    content = _get(obj, "content")
    if content is not None:  # chat 格式
        chosen = [_get(tok, "logprob") for tok in content]
        top = [
            [_get(a, "logprob") for a in (_get(tok, "top_logprobs") or [])]
            for tok in content
        ]
        return from_token_logprobs(chosen, top)

    token_logprobs = _get(obj, "token_logprobs")
    if token_logprobs is not None:  # legacy completions 格式
        tops = _get(obj, "top_logprobs") or [{}] * len(token_logprobs)
        pairs = [
            (c, list((alts or {}).values()))
            for c, alts in zip(token_logprobs, tops)
            if c is not None
        ]
        return from_token_logprobs([c for c, _ in pairs], [a for _, a in pairs])

    raise ValueError(
        "no token log-probabilities found. Request them with "
        f"logprobs=True, top_logprobs={TOP_LOGPROBS}."
    )


def as_features(x: Any) -> np.ndarray:
    """把 ``[T, 4]`` 数组 / 行列表 / OpenAI 响应统一成 ``[T, 4]`` feature 数组。"""
    if isinstance(x, np.ndarray):
        arr = x
    elif isinstance(x, (list, tuple)) and (
        len(x) == 0 or isinstance(x[0], (list, tuple, np.ndarray))
    ):
        arr = np.asarray(x, dtype=np.float32)
    else:
        return from_openai(x)
    return np.asarray(arr, dtype=np.float32).reshape(-1, N_FEATURES)


def validate_features(feats: np.ndarray) -> None:
    """校验契约：形状 ``[T, 4]``、float32、无 NaN。（用于 DeviceRouterBench 对齐。）"""
    arr = as_features(feats)
    if arr.ndim != 2 or arr.shape[1] != N_FEATURES:
        raise ValueError(f"features must be [T, {N_FEATURES}], got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"features must be float, got {arr.dtype}")
    if not np.isfinite(arr).all():
        raise ValueError("features contain NaN/Inf")


# ---- 阈值 / 校准契约 ---------------------------------------------------------


def threshold_for_ship_rate(scores: Sequence[float], ship_rate: float) -> float:
    """使 top ``ship_rate`` 比例的请求被 ship 的阈值（无需标签）。"""
    if not 0.0 <= ship_rate <= 1.0:
        raise ValueError("ship_rate must be in [0, 1]")
    return float(np.quantile(np.asarray(scores, dtype=float), 1.0 - ship_rate))


def threshold_for_accuracy(
    scores: Sequence[float],
    labels: Sequence[int],
    min_accuracy: float,
    min_shipped: int = 10,
) -> float:
    """在被 ship 答案准确率 ≥ ``min_accuracy`` 前提下尽可能低（多 ship）的阈值。"""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    precision = np.cumsum(y) / np.arange(1, len(s) + 1)
    best = None
    for k in range(len(s), 0, -1):
        tied_below = k < len(s) and s[k] == s[k - 1]
        if k >= min_shipped and not tied_below and precision[k - 1] >= min_accuracy:
            best = float(s[k - 1])
            break
    return best if best is not None else float(np.nextafter(s[0], np.inf)) if len(s) else 1.0


def threshold_for_loss(
    scores: Sequence[float], labels: Sequence[int], max_loss: float
) -> float:
    """错误 ship 占比 ≤ ``max_loss``（占全体请求比例）的最低阈值。"""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    loss = np.cumsum(1.0 - y) / max(1, len(s))
    ok = np.nonzero(loss <= max_loss)[0]
    if len(ok) == 0:
        return float(np.nextafter(s[0], np.inf)) if len(s) else 1.0
    return float(s[ok[-1]])


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """ROC 下面积（并列记半）。无正/负样本时返回 NaN。"""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def report(scores: Sequence[float], labels: Sequence[int], threshold: float) -> dict:
    """在给定阈值下的 ship 率与被 ship 答案准确率等。"""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    ship = s >= threshold
    return {
        "threshold": float(threshold),
        "n": int(len(s)),
        "ship_rate": float(ship.mean()) if len(s) else 0.0,
        "accuracy_shipped": float(y[ship].mean()) if ship.any() else None,
        "accuracy_small_model": float(y.mean()) if len(s) else None,
        "auroc": auroc(s, y),
    }