"""扩展口径核实：拉 T2 最新 + T0 奠基 + 补漏 T1 的 arXiv 元数据/摘要，锁定待补口径清单。

指数退避重试 5 次；输出标题/日期/摘要，落盘 data/extended_verify.json。
"""
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

NS = {"atom": "http://www.w3.org/2005/Atom"}

IDS = [
    # T2 最新（survey.md 里重点，尚未全文口径）
    ("2610.12242", "TokenRouter"), ("2612.18311", "MoER"), ("2612.15189", "CoSTA"),
    ("2612.10269", "Relay-Router"), ("2611.10193", "PISA"), ("2612.07500", "Three-Types"),
    ("2612.10245", "CodeRouteBench"), ("2612.02027", "BABR"), ("2611.15911", "Smart-Routing"),
    ("2611.17241", "Ballad"), ("2611.05835", "ADP-HT"), ("2612.18560", "PBShareRouter"),
    ("2612.09187", "TokenSpend"), ("2611.13176", "SHADOWPREFILL"), ("2611.20417", "MARC"),
    ("2611.30162", "AdaptRouter"), ("2611.13209", "ARoute"), ("2610.35230", "CarbonRouter"),
    # T0 奠基
    ("2305.05176", "FrugalGPT"), ("2406.18665", "RouteLLM-Paper"), ("2406.04692", "MoA"),
    ("2404.14618", "Hybrid-LLM"), ("2403.12031", "RouterBench"), ("2409.19886", "RouterDC"),
    ("2410.13284", "Self-REF"),
    # T1 补漏（尚未全文口径）
    ("2605.18859", "TwinRouterBench"), ("2601.07206", "LLMRouterBench"),
]


def fetch(url, retries=5, timeout=45.0):
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read().decode("utf-8")
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 ** attempt)
    print(f"  [give-up] {last}")
    return None


def main():
    got = {}
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({
        "id_list": ",".join(i for i, _ in IDS), "max_results": len(IDS)})
    xml = fetch(url)
    if xml:
        root = ET.fromstring(xml)
        for e in root.findall("atom:entry", NS):
            aid = (e.find("atom:id", NS).text or "").rsplit("/abs/", 1)[-1]
            base = aid.split("v")[0]
            title = " ".join((e.find("atom:title", NS).text or "").split())
            pub = (e.find("atom:published", NS).text or "")[:10]
            summ = " ".join((e.find("atom:summary", NS).text or "").split())
            got[base] = {"title": title, "published": pub, "summary": summ}

    resolved, missing = [], []
    for aid, label in IDS:
        if aid in got:
            resolved.append((aid, label, got[aid]))
        else:
            missing.append((aid, label))
    print(f"解析成功 {len(resolved)}/{len(IDS)}；失败 {len(missing)}")
    for aid, label, g in resolved:
        print(f"\n[{label}] {aid}  {g['published']}\n  {g['title']}\n  {g['summary'][:260]}")
    if missing:
        print("\n== 失败 ==", missing)
    Path("data/extended_verify.json").write_text(
        json.dumps({aid: {"label": label, **got[aid]} for aid, label, _ in resolved},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[保存] data/extended_verify.json")


if __name__ == "__main__":
    main()