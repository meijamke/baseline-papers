"""推理时路由：小模型当路由器，依前 K 步历史预测子任务 → 选模型 → 拼 skill。

论文：推理时小模型当路由器，依前 3 步历史预测子任务 → 选模型 → 拼 skill。本实现把
「小模型当路由器」抽象为可注入的 ``SubtaskPredictor``；离线默认用规则式预测器（对识别
规则打分取 argmax），接真实小模型只需替换 predictor。路由决策结构本身不变。
"""

from __future__ import annotations

from typing import Mapping, Sequence, Tuple

from . import models
from .models import (
    DEFAULT_SUBTASK,
    HISTORY_STEPS,
    MODEL_LARGE,
    MODEL_SMALL,
    Endpoint,
    IdentificationRule,
    RouterDecision,
    RouterKnowledge,
)


class SubtaskPredictor:
    """可注入接口：给定最近 K 步历史，预测子任务 + 置信度。"""

    def predict(
        self, history: Sequence[str], knowledge: RouterKnowledge
    ) -> Tuple[str, float]:
        raise NotImplementedError


class RuleBasedSubtaskPredictor(SubtaskPredictor):
    """规则式离线预测器：对每个子任务的识别规则在历史文本上打分，取 argmax。"""

    def predict(
        self, history: Sequence[str], knowledge: RouterKnowledge
    ) -> Tuple[str, float]:
        text = " ".join(history[-HISTORY_STEPS:])
        names = [d.name for d in knowledge.subtasks] or [DEFAULT_SUBTASK]
        rules_by: dict = {name: [] for name in names}
        for rule in knowledge.rules:
            rules_by.setdefault(rule.subtask, []).append(rule)

        scores = {name: sum(r.score(text) for r in rules_by.get(name, ())) for name in names}
        total = sum(scores.values())
        if total <= 0:
            # 无规则命中：回落到第一个子任务（策略对未知子任务默认回落到大模型）。
            return names[0], 0.0
        best = max(names, key=lambda name: scores[name])
        return best, scores[best] / total


def route(
    history: Sequence[str],
    knowledge: RouterKnowledge,
    predictor: SubtaskPredictor,
    endpoints: Mapping[str, Endpoint],
) -> RouterDecision:
    """一次路由决策：预测子任务 → 查路由策略得模型 → 附 (子任务, 模型) skill。

    ``history`` 是最近若干步的文本序列；为便利也接受单个字符串（当作单步历史）。
    """
    if isinstance(history, str):
        history = [history]
    subtask, confidence = predictor.predict(history, knowledge)
    model = knowledge.strategy.model_for(subtask)
    skill = knowledge.skill_for(subtask, model)
    endpoint = endpoints[model]
    return RouterDecision(
        subtask=subtask,
        model=model,
        endpoint=endpoint,
        skill_text=skill.text if skill is not None else None,
        confidence=confidence,
    )


def route_batch(
    histories: Sequence[Sequence[str]],
    knowledge: RouterKnowledge,
    predictor: SubtaskPredictor,
    endpoints: Mapping[str, Endpoint],
) -> list:
    return [route(h, knowledge, predictor, endpoints) for h in histories]