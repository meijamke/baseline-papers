"""离线 demo：用官方 search 循环 + 内置 scripted 替身跑完整端-云 harness（无 GPU / 无网络）。

等价于官方 ``pytest`` 里 ``tests/test_search.py`` 用 fake model servers 覆盖的路径，但通过本
adapter 的公共 API 调用：一个云端 frontier（scripted）+ 一个本地 SLM 子代理（scripted）在自建
BM25 语料上完成一次「委派 → 检索 → 报告 → 最终答案」，并把 usage ledger 映射成
DeviceRouterBench 口径输出。

两个后端都是内置替身（返回 scripted 的 Anthropic SSE 与假 SLM 工具调用），**不含真实
LLM、不含付费 API、不含 vLLM**；只用来展示「主循环→云、子任务→端」的角色指派与
「frontier 成本 + 独立延迟」的口径，不代表真实准确率或论文数值。

scripted 替身与 fake-model 约定取自官方 ``tests/test_search.py``（Apache-2.0）。

运行（必须以模块方式运行：官方 ``bm25.build`` 用 multiprocessing，Windows 下
``python -c`` 会因 spawn 重导入 stdin 失败）：

    cd implementations/delegent
    python -m delegent_harness.offline
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from .adapter import get_delegent, to_bench_result

SEED_DOCS = {
    "mars.txt": "---\ntitle: Mars\n---\nMars has two moons, Phobos and Deimos. It is red.",
    "venus.txt": "Venus has no moons. It rotates very slowly, retrograde.",
}
QUESTION = "How many moons does Mars have, and what are their names?"


class _ScriptedSLM:
    """本地 SLM 子代理替身：第 1 步调 ``search``，第 2 步调 ``finish`` 给出带证据的报告。"""

    def __init__(self, model: str = "Qwen3.8-27B-FP8"):
        self.model = model
        self.calls = 0

    def chat(self, messages, tools=None, tool_choice="auto", thinking=False, sampling=None, **kw):
        self.calls += 1
        if self.calls == 1:
            call = {"id": "c1", "function": {"name": "search",
                                             "arguments": json.dumps({"query": ["moons of Mars"]})}}
            return {"content": "", "tool_calls": [call]}, {"prompt_tokens": 100, "completion_tokens": 10}
        finish = {"id": "c2", "function": {"name": "finish", "arguments": json.dumps({
            "answer": "Phobos and Deimos", "confidence": "90%",
            "evidences": [{"evidence": "Mars has two moons, Phobos and Deimos",
                           "url": "/corpus/mars.txt"}]})}}
        return {"content": "", "tool_calls": [finish]}, {"prompt_tokens": 300, "completion_tokens": 30}


class _ScriptedFrontier:
    """云端 frontier 替身：第 1 轮委派一个 subtask 给 Delegate，第 2 轮给出最终答案。"""

    def __init__(self, model: str = "gpt-x"):
        self.model = model
        self.turns = 0

    def stream(self, payload, usage_sink, **kw):
        from delegent.sse import message_stream

        self.turns += 1
        usage_sink({"input_tokens": 500, "cached_input_tokens": 400, "output_tokens": 20})
        if self.turns == 1:
            content = [{"type": "tool_use", "id": "t1", "name": "Delegate",
                        "input": {"task": "find the moons of Mars", "deliverable": "their names"}}]
        else:
            content = [{"type": "text", "text": "Exact Answer: Phobos and Deimos"}]
        yield message_stream(content, self.model)


def make_corpus(tmp: Path):
    """自建包含两篇文档的本地 BM25 语料 + 索引（官方 ``delegent.index`` 的进程内路径）。"""
    d = get_delegent()
    root = tmp / "corpus"
    root.mkdir()
    for name, text in SEED_DOCS.items():
        (root / name).write_text(text)
    d.bm25.build(root, tmp / "index", workers=1, buckets=1 << 12)
    return d.corpus.LocalCorpus(root, tmp / "index")


def run_demo() -> dict:
    """跑一次离线端-云 harness，返回 DemoRun（raw result + bench 映射 + ledger 汇总）。"""
    d = get_delegent()
    # ignore_cleanup_errors：官方 Bm25Index 以 mmap_mode='r' 打开索引 .npy，Windows 上
    # 文件句柄在对象回收前会锁住临时目录；del + gc 后尽量释放，仍留一道非致命保险。
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        corpus = make_corpus(tmp)
        frontier, slm = _ScriptedFrontier(), _ScriptedSLM()
        delegate = d.delegate.Delegate(slm, corpus)
        ledger = d.ledger.Ledger()
        raw = d.agent.answer(QUESTION, frontier, corpus, delegate, ledger=ledger,
                             frontier_model=frontier.model)
        prices = {"gpt-x": (2.0, 0.10, 10.0)}
        # 释放 mmap 的 BM25 索引句柄，再退出临时目录（Windows 文件锁）。
        del delegate, corpus
        import gc
        gc.collect()
    return {
        "question": QUESTION,
        "raw": raw,
        "bench": to_bench_result(raw, prices, frontier_model=frontier.model),
        "ledger": ledger.rows,
        "ledger_summary": _ledger_summary(ledger.rows, prices),
    }


def _ledger_summary(rows, prices):
    from .contract import frontier_cost, tier_for_role

    return {
        "frontier_cost_usd": round(frontier_cost(rows, prices), 6),
        "roles": [r["role"] for r in rows],
        "tiers": [tier_for_role(r["role"]) for r in rows],
    }


def main() -> None:
    """命令行演示：打印委派/答案/成本/延迟/端-云指派口径。"""
    out = run_demo()
    raw, bench = out["raw"], out["bench"]
    print("Delegent 接入 demo（官方 search 循环 + 内置 scripted 前端/SLM；无 GPU/网络）。")
    print(f"question : {out['question']}")
    print(f"answer   : {bench['answer']}")
    print()
    print(f"委派     : {bench['n_delegations']} 个 subtask（SLM 共 {bench['slm_calls']} 步）")
    print(f"端/云指派: calls_by_role={out['ledger_summary']['roles']} → tiers={out['ledger_summary']['tiers']}")
    print(f"frontier 成本: ${bench['frontier_cost_usd']:.6f}（纯货币 $/token，含 prompt caching）")
    print(f"wall-clock   : {time_summary(out)}")
    print()
    print("DeviceRouterBench 映射（to_bench_result）:")
    print(json.dumps(bench, indent=2, ensure_ascii=False, default=str))


def time_summary(out) -> str:
    s = out["ledger_summary"]
    return f"{out['raw']['seconds']}s 任务级 · 角色行 {s['roles']} · 各自 seconds 见 ledger"


if __name__ == "__main__":
    main()