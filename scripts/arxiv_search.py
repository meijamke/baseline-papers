"""独立 arXiv 兜底检索（调研阶段 · 可复现）。

用一组关键词查询 arXiv API，筛选 2026 年收录，按日期倒序，去重后输出
标题/编号/日期/摘要首句。网络失败按**指数退避重试 5 次**（1/2/4/8/16s），不直接放弃。
输出：stdout 摘要 + 落盘 data/arxiv_search_results.json。

检索关键词（本文件即关键词记录，`name` -> query）：
"""

import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

NS = {"atom": "http://www.w3.org/2005/Atom"}

# name -> arXiv search_query（这是「用了哪些关键词」的权威记录）
QUERIES = {
    "model-routing": 'all:"model routing"',
    "llm-router": 'all:"LLM routing" OR all:"LLM router"',
    "cascade-llm": 'all:cascade AND all:router AND (all:LLM OR all:"language model")',
    "edge-cloud": '(all:"edge-cloud" OR all:"device-cloud" OR all:"cloud-edge" OR all:"on-device") AND (all:inference OR all:LLM OR all:"language model")',
    "agent-routing": 'all:"agentic routing" OR all:"agent routing" OR all:"multi-turn routing"',
    "collab-inference": 'all:"collaborative inference" AND all:edge',
    "speculative-routing": 'all:"speculative decoding" OR all:"speculative routing"',
    "token-level": 'all:"token-level routing" OR all:"token routing"',
    "edge-inference": 'all:"edge inference"',
}


def fetch(url: str, retries: int = 5, timeout: float = 40.0):
    """GET，失败按指数退避重试 retries 次；最终失败返回 None。"""
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read().decode("utf-8")
        except Exception as e:  # noqa: BLE001
            last = e
            wait = 2 ** attempt  # 1,2,4,8,16 s
            time.sleep(wait)
    print(f"  [give-up after {retries} retries] {last}")
    return None


def Search(query: str, max_results: int = 100, pages: int = 5):
    """GET 多页（每页 max_results 条），合并去重；失败按指数退避。

    原实现只取首页 25 条且按提交日期倒序，早月（如 6/7 月）论文会被
    截断挤出，导致时间范围覆盖前移。此处改为翻页拉取，直到返回不足一页。
    """
    out = []
    for page in range(pages):
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({
            "search_query": query, "start": page * max_results,
            "max_results": max_results,
            "sortBy": "submittedDate", "sortOrder": "descending",
        })
        xml = fetch(url)
        if xml is None:
            break
        root = ET.fromstring(xml)
        got = 0
        for entry in root.findall("atom:entry", NS):
            got += 1
            eid = (entry.find("atom:id", NS).text or "").rsplit("/abs/", 1)[-1]
            title = " ".join((entry.find("atom:title", NS).text or "").split())
            published = (entry.find("atom:published", NS).text or "")[:10]
            summary = " ".join((entry.find("atom:summary", NS).text or "").split())
            out.append({"id": eid, "title": title, "published": published,
                        "summary_head": summary[:240]})
        if got < max_results:
            break  # 已到末页
        time.sleep(3)  # 翻页间隔，遵守 arXiv API >=3s 建议
    seen, uniq = set(), []
    for r in out:
        if r["id"] not in seen:
            seen.add(r["id"])
            uniq.append(r)
    return uniq


def main():
    import os
    os.makedirs("data", exist_ok=True)
    results = {}
    for name, q in QUERIES.items():
        rows = [r for r in Search(q) if r["id"].startswith("26")]
        # 去重（按 id）
        seen, uniq = set(), []
        for r in rows:
            if r["id"] not in seen:
                seen.add(r["id"])
                uniq.append(r)
        results[name] = uniq
        print(f"\n===== {name} :: {q}  ->  {len(uniq)} 篇(2026) =====")
        for r in uniq[:15]:
            print(f"  {r['id']}  {r['published']}  {r['title'][:92]}")
        time.sleep(3)  # arXiv API 建议 >=3s 间隔
    with open("data/arxiv_search_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\n[保存] data/arxiv_search_results.json")


if __name__ == "__main__":
    main()