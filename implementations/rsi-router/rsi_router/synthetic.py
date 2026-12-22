"""合成数据降级：离线替代论文的真实 agentic 轨迹与 LLM 演化。

论文的轨迹来自真实 benchmark、演化由 Codex proposal agent 驱动；本实现无真实 LLM，
用**显式合成**的轨迹与确定性的规则/启发式替代（见 README §fidelity）。所有随机性都来自
显式种子：``make_synthetic_traces(seed=...)`` 生成同一份数据，演化主循环也用同一种子，
固定种子即完全可复现。

合成数据设计：每个子任务有一个「小模型胜任概率」``small_competence``，大模型胜任概率
恒为 ``LARGE_COMPETENCE``；每个实例再抽一个难度 ``d``，``d <= 胜任概率`` 即成功。这样
「小模型擅长简单子任务、大模型兜底困难子任务」的结构使路由策略真正有意义——把简单子任务
路由到小模型可省成本，把困难子任务路由到大模型可回补质量。
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

from . import models
from .models import (
    Endpoint,
    IdentificationRule,
    LARGE_MODEL_ID,
    MODEL_LARGE,
    MODEL_SMALL,
    RouterKnowledge,
    RoutingStrategy,
    SMALL_MODEL_ID,
    Skill,
    SubtaskDefinition,
    TraceStep,
    Trajectory,
    count_tokens,
)

# 子任务目录：名称 → (关键词, 小模型胜任概率, 文本模板)。
# 关键词同时用于合成文本（保证可被识别规则命中）与离线 Subtask Mining 的判别依据。
CATALOG: Dict[str, Tuple[Tuple[str, ...], float, str]] = {
    "translation": (
        ("translate", "phrase", "spanish", "french", "german", "chinese"),
        0.95,
        "translate the phrase {w} into {lang}",
    ),
    "summarization": (
        ("summarize", "passage", "summary", "condense"),
        0.85,
        "summarize the passage about {topic}",
    ),
    "retrieval": (
        ("retrieve", "document", "search", "find", "lookup"),
        0.65,
        "retrieve the document about {topic}",
    ),
    "arithmetic": (
        ("compute", "sum", "add", "multiply", "divide", "subtract"),
        0.45,
        "compute the sum of {n1} and {n2}",
    ),
    "reasoning": (
        ("reason", "why", "explain", "infer", "conclude"),
        0.25,
        "reason about why {topic} happens",
    ),
    "code": (
        ("implement", "python", "function", "code", "def", "bug"),
        0.15,
        "implement a python function to {task}",
    ),
}

SUBTASK_NAMES: Tuple[str, ...] = tuple(CATALOG.keys())

LARGE_COMPETENCE = 0.98  # 大模型几乎总成功，仅在极难实例失败（触发 skill 演化）
SKILL_BOOST = 0.05       # 合成 skill 收益（离线替代真实质量提升）

# 模板填充词表（种子采样）。
_WORD = ("good morning", "thank you", "see you later", "welcome back")
_LANG = ("Spanish", "French", "German", "Chinese")
_TOPIC = ("the climate report", "the medical record", "the meeting notes", "the legal brief")
_N1 = (12, 34, 7, 51, 90)
_N2 = (18, 5, 23, 40, 66)
_TASK = (
    "sort a list of names",
    "count the words in a file",
    "parse a date string",
    "compute the average",
)


def _fill(subtask: str, rng: random.Random) -> str:
    template = CATALOG[subtask][2]
    return template.format(
        w=rng.choice(_WORD),
        lang=rng.choice(_LANG),
        topic=rng.choice(_TOPIC),
        n1=rng.choice(_N1),
        n2=rng.choice(_N2),
        task=rng.choice(_TASK),
    )


def _make_step(subtask: str, rng: random.Random) -> TraceStep:
    text = _fill(subtask, rng)
    d = rng.random()  # 实例难度 ∈ [0,1]
    small_c = CATALOG[subtask][1]
    return TraceStep(
        text=text,
        subtask=subtask,
        large_succeeds=d <= LARGE_COMPETENCE,
        small_succeeds=d <= small_c,
        large_with_skill=d <= min(1.0, LARGE_COMPETENCE + SKILL_BOOST),
        small_with_skill=d <= min(1.0, small_c + SKILL_BOOST),
        input_tokens=count_tokens(text),
        output_tokens=rng.randint(5, 30),
    )


def make_synthetic_traces(
    n_trajectories: int = 12, steps_per: int = 4, seed: int = 0
) -> List[Trajectory]:
    """生成合成轨迹。子任务按轮转铺满以保证覆盖；难度/填充词由种子 RNG 决定。"""
    rng = random.Random(seed)
    traces: List[Trajectory] = []
    for t in range(n_trajectories):
        steps = []
        for i in range(steps_per):
            subtask = SUBTASK_NAMES[(t * steps_per + i) % len(SUBTASK_NAMES)]
            steps.append(_make_step(subtask, rng))
        traces.append(Trajectory(tuple(steps)))
    return traces


def make_synthetic_datasets(
    mining_n: int = 12,
    mining_steps: int = 4,
    validation_n: int = 8,
    validation_steps: int = 4,
    seed: int = 0,
) -> Tuple[List[Trajectory], List[Trajectory]]:
    """挖掘集与验证集（不同种子段，保证无共享步骤）。"""
    mining = make_synthetic_traces(mining_n, mining_steps, seed)
    validation = make_synthetic_traces(validation_n, validation_steps, seed + 10_000)
    return mining, validation


def default_knowledge() -> RouterKnowledge:
    """初始「注入」知识包：目录级子任务定义 + 关键词规则 + 全大模型策略 + 空 skill。"""
    subtasks = tuple(
        SubtaskDefinition(
            name=name,
            description=f"Subtask '{name}': characterized by keywords {keywords}.",
        )
        for name, (keywords, _, _) in CATALOG.items()
    )
    rules = tuple(
        IdentificationRule(subtask=name, keywords=keywords, weight=1.0)
        for name, (keywords, _, _) in CATALOG.items()
    )
    strategy = RoutingStrategy(
        "all-large", {name: MODEL_LARGE for name in SUBTASK_NAMES}
    )
    return RouterKnowledge(subtasks=subtasks, rules=rules, strategy=strategy, skills=())


def make_default_endpoints() -> Dict[str, Endpoint]:
    """论文固定的两个候选 endpoint：大模型（云/边）+ 小模型（端）。"""
    return {
        MODEL_LARGE: Endpoint("cloud", LARGE_MODEL_ID, MODEL_LARGE),
        MODEL_SMALL: Endpoint("on-device", SMALL_MODEL_ID, MODEL_SMALL),
    }