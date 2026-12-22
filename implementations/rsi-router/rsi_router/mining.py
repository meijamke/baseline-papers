"""Stage ① Subtask Mining 的离线替代。

论文由 Codex proposal agent 从轨迹**挖掘子任务定义 + 识别规则**；本实现用确定性的
规则式挖掘：按（合成）轨迹的子任务标签分组，对每组提取「最能区分该子任务」的判别性
关键词，生成子任务定义与识别规则。这是对 LLM 挖掘的显式降级（见 README §fidelity），
挖掘过程确定性、幂等。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, Sequence, Tuple

from . import models
from .models import IdentificationRule, SubtaskDefinition, Trajectory, tokenize


class SubtaskMiner:
    """可注入接口：从轨迹挖掘 (子任务定义, 识别规则)。"""

    def mine(
        self, traces: Sequence[Trajectory]
    ) -> Tuple[Tuple[SubtaskDefinition, ...], Tuple[IdentificationRule, ...]]:
        raise NotImplementedError


class RuleBasedSubtaskMiner(SubtaskMiner):
    """规则式离线挖掘：按子任务标签分组，取判别性关键词（in_frac − out_frac）。"""

    def __init__(self, top_k: int = 5, min_score: float = 0.5):
        self.top_k = top_k
        self.min_score = min_score

    def mine(
        self, traces: Sequence[Trajectory]
    ) -> Tuple[Tuple[SubtaskDefinition, ...], Tuple[IdentificationRule, ...]]:
        steps_by: dict = defaultdict(list)
        all_steps = []
        for traj in traces:
            for step in traj.steps:
                steps_by[step.subtask].append(step)
                all_steps.append(step)

        if not all_steps:
            return (), ()

        definitions = []
        rules = []
        for name in sorted(steps_by):
            keywords = self._discriminative(name, steps_by[name], all_steps)
            definitions.append(
                SubtaskDefinition(
                    name=name,
                    description=(
                        f"Subtask '{name}': characterized by keywords {keywords or ()}."
                    ),
                )
            )
            if keywords:
                rules.append(
                    IdentificationRule(subtask=name, keywords=tuple(keywords), weight=1.0)
                )
        return tuple(definitions), tuple(rules)

    def _discriminative(
        self, name: str, steps: Sequence, all_steps: Sequence
    ) -> Tuple[str, ...]:
        # 每组 step 内去重的 token 频次；in_frac 越高、out_frac 越低越具判别性。
        in_tokens = Counter()
        for s in steps:
            in_tokens.update(set(tokenize(s.text)))
        n_in = len(steps)
        n_out = len(all_steps) - n_in

        out_tokens = Counter()
        for s in all_steps:
            if s.subtask != name:
                out_tokens.update(set(tokenize(s.text)))

        scored = []
        for tok in in_tokens:
            in_frac = in_tokens[tok] / n_in
            out_frac = (out_tokens[tok] / n_out) if n_out else 0.0
            scored.append((in_frac - out_frac, tok))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return tuple(tok for diff, tok in scored if diff >= self.min_score)[: self.top_k]