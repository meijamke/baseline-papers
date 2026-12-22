"""状态空间：热裕量 5 档 × 复杂度 3 箱 = 15 状态，及下标双向映射。

论文口径（`notes/2609.30270-HybridInfer.md`）：

- 状态 =（热裕量 5 档 × 复杂度 3 箱）= 15；
- 复杂度 = `word_count + 20·multiStepFlag`，两个阈值 **30 / 70**。

阈值落在哪一箱按「左闭右开」约定：`<30` → 箱 0（简单）、`[30,70)` → 箱 1（中等）、
`>=70` → 箱 2（复杂）。热裕量是离散 0..4 五档（4=最充裕），越界时夹取到 [0,4]。
"""

from __future__ import annotations

N_HEADROOM_BINS: int = 5
N_COMPLEXITY_BINS: int = 3
N_STATES: int = N_HEADROOM_BINS * N_COMPLEXITY_BINS  # = 15

# 论文：复杂度 = word_count + 20·multiStepFlag，30/70 两阈值。
COMPLEXITY_THRESHOLDS: tuple[int, int] = (30, 70)
MULTI_STEP_WEIGHT: int = 20

# 可读标签（仅用于打印/文档，不参与数值计算）。
HEADROOM_LABELS: tuple[str, ...] = ("h0", "h1", "h2", "h3", "h4")
COMPLEXITY_LABELS: tuple[str, ...] = ("simple", "medium", "complex")


def complexity_score(word_count: int, multi_step: bool) -> int:
    """复杂度原始分 = word_count + 20·multiStepFlag。"""
    return word_count + (MULTI_STEP_WEIGHT if multi_step else 0)


def complexity_bin(word_count: int, multi_step: bool) -> int:
    """复杂度分 → 箱下标 0/1/2（阈值 30/70，左闭右开）。"""
    score = complexity_score(word_count, multi_step)
    if score < COMPLEXITY_THRESHOLDS[0]:
        return 0
    if score < COMPLEXITY_THRESHOLDS[1]:
        return 1
    return 2


def clamp_headroom(headroom: int) -> int:
    """热裕量夹取到 [0, N_HEADROOM_BINS-1]。"""
    return max(0, min(N_HEADROOM_BINS - 1, headroom))


def state_index(headroom_bin: int, complexity_bin: int) -> int:
    """(热裕量档, 复杂度箱) → 扁平状态下标 0..14。

    行主序：`headroom_bin * 3 + complexity_bin`。
    """
    return clamp_headroom(headroom_bin) * N_COMPLEXITY_BINS + complexity_bin


def state_components(index: int) -> tuple[int, int]:
    """扁平状态下标 → (热裕量档, 复杂度箱)。"""
    return divmod(index, N_COMPLEXITY_BINS)
