"""离线 demo：用官方 verifier + 内置 stand-in 后端跑完整路由流程。

与官方 `prorouter demo` 等价，但通过本 adapter 的公共 API 调用。两个后端都是内置
替身（返回合成 log-probs 与答案），**无 GPU、无网络、无真实 LLM、无付费 API**，
只用来展示「小模型先答 → verifier 打分 → 达标 ship / 否则 escalate」的路由流程，
不代表真实准确率。

stand-in 数据与合成 log-probs 构造取自官方 `prorouter/cli.py`（Apache-2.0）。
"""

from __future__ import annotations

import math
from typing import Any, List, Tuple

import numpy as np

from .adapter import get_prorouter

# (question, small-model answer, large-model answer, small-model confidence)
_DEMO: List[Tuple[str, str, str, float]] = [
    ("What is the capital of France?", "Paris", "Paris", 0.998),
    ("What is 17 * 23?", "391", "391", 0.97),
    ("Translate 'good morning' to Spanish.", "Buenos días", "Buenos días", 0.99),
    ("How many moons does Mars have?", "Two", "Two: Phobos and Deimos.", 0.93),
    ("What is the 20th prime number?", "67", "71", 0.42),
    ("Which year did the Treaty of Westphalia end the Thirty Years' War?",
     "1658", "1648", 0.38),
    ("What is the derivative of x^x?", "x * x^(x-1)", "x^x * (ln x + 1)", 0.40),
    ("Name the author of 'One Hundred Years of Solitude'.",
     "Gabriel García Márquez", "Gabriel García Márquez", 0.995),
]


def _fake_logprobs(n_tokens: int, confidence: float, rng) -> dict:
    """合成 OpenAI 风格 log-probs：top-1 概率贴近 `confidence`（同官方 demo）。"""
    content = []
    for _ in range(n_tokens):
        p = float(min(0.9999, max(0.05, confidence + rng.normal(0, 0.03))))
        rest = [(1 - p) * 0.5 ** (i + 1) for i in range(19)]
        top = [
            {"token": f"t{i}", "logprob": math.log(max(q, 1e-12))}
            for i, q in enumerate([p] + rest)
        ]
        content.append({"token": "t0", "logprob": top[0]["logprob"], "top_logprobs": top})
    return {"content": content}


def _demo_backends() -> Tuple[Any, Any]:
    rng = np.random.default_rng(0)
    table = {q: (small, large, conf) for q, small, large, conf in _DEMO}

    def small(messages, **params):
        answer, _, conf = table[messages[-1]["content"]]
        n = max(2, len(answer.split()) * 2)
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": answer},
                    "logprobs": _fake_logprobs(n, conf, rng),
                }
            ]
        }

    def large(messages, **params):
        return {
            "choices": [
                {"message": {"role": "assistant", "content": table[messages[-1]["content"]][1]}}
            ]
        }

    return small, large


def run_demo() -> dict:
    """路由官方 demo 的 8 个问题，返回结果列表与统计（等价于 `prorouter demo`）。"""
    pr = get_prorouter()
    small, large = _demo_backends()
    router = pr.Router(small=small, large=large)  # Verifier.from_pretrained()

    results = []
    for q, *_ in _DEMO:
        results.append(router.chat([{"role": "user", "content": q}]))

    return {
        "results": results,
        "stats": dict(router.stats),
        "ship_rate": router.ship_rate,
    }


def main() -> None:
    """命令行演示（打印与官方 demo 相同的 score/route/answer 表）。"""
    out = run_demo()
    results = out["results"]
    router = get_prorouter()
    print("Pro-Router 接入 demo（官方 verifier + 内置 stand-in 后端；无 GPU/网络）。")
    print(f"verifier: {router.Verifier.from_pretrained()}\n")
    print(f"{'score':>6}  {'route':<9} {'question':<44} answer")
    for r in results:
        route = "ship" if not r.escalated else "escalate"
        print(f"{r.score:6.3f}  {route:<9} {str(r.text):<44} {r.text}")
    s = out["stats"]
    print(
        f"\n{s['shipped']} of {s['requests']} answered by the small model "
        f"(ship rate {out['ship_rate']:.0%}); {s['escalated']} escalated."
    )


if __name__ == "__main__":
    main()