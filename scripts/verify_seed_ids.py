"""种子清单批量核实（补「未核实」缺口）。

把 AgentRouter 清单里除「已核实 15 篇」外的全部 arXiv 编号，用 id_list 批量查询，
报告哪些解析成功（标题/日期）+ 哪些解析失败（编号有误/不存在）。
网络失败指数退避重试 5 次（1/2/4/8/16s）。
"""
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

NS = {"atom": "http://www.w3.org/2005/Atom"}

# (arxiv_id, 简称) —— 全部来自 AgentRouter/docs/模型路由·2026最新论文清单.md
SEED = [
    ("2610.25985", "NIOCIS"), ("2610.19292", "Whose-turn"), ("2602.06025", "BudgetMem"),
    ("2610.35690", "EvoRouter"), ("2610.27822", "COMPASS"),
    ("2611.10193", "PISA"), ("2609.38585", "FlexRouter"),
    ("2502.18482", "MixLLM"), ("2610.26511", "RouterWorld"),
    ("2610.07354", "Eval-Escalation"), ("2611.04098", "Strong-Reasoners"), ("2610.28767", "SkillEval"),
    ("2610.02762", "Dynamic-Routers"), ("2611.01174", "TRIAGE"), ("2610.02972", "CreateScore"),
    ("2610.23249", "Who-Pays"), ("2611.11659", "RADE"), ("2610.21270", "Audit-Escalation"),
    ("2610.19804", "E2D-PMSide"),
    ("2605.18796", "UCCI"), ("2602.19509", "Pyramid-MoA"), ("2604.12262", "CascadeDebate"),
    ("2611.05394", "Feasibility-Condition"),
    ("2605.16604", "R2V"), ("2609.32917", "Planner-as-Router"), ("2608.24087", "Knowing-When"),
    ("2605.18859", "TwinRouterBench"), ("2610.12651", "SynAct"), ("2609.33119", "MedRouter"),
    ("2603.18743", "Memento-Skills"), ("2610.41089", "CIRCE"), ("2611.11565", "Actions-EARN"),
    ("2610.41143", "TalentRL"), ("2610.38796", "Routed-CL"), ("2610.31709", "Mining-DesignSpace"),
    ("2610.35966", "EMMA"), ("2611.08950", "AIM"), ("2610.21411", "Jev-LiteMAS"),
    ("2610.33375", "AgentOrch"), ("2610.19316", "Truthful-Payment"),
    ("2610.11358", "RaReCache"), ("2610.22863", "KV-Residency"),
    ("2609.07786", "Signed-Rescue"), ("2609.08306", "HoneyRoute"), ("2611.07534", "Route-Before"),
    ("2611.04878", "TraceRouter++"),
    ("2603.21354", "Workload-Router-Pool"), ("2606.22840", "RLM-Cascade"), ("2609.10372", "PACE"),
    ("2610.14686", "Vesta"),
    ("2611.07928", "ZeroRAG"), ("2607.08116", "MORES"), ("2604.02945", "MSAO"),
    ("2611.07093", "Fed-MoE"),
    ("2603.30035", "NeuralUCB"), ("2607.23765", "WISERouter"), ("2602.02061", "User-Retrials"),
    ("2602.03478", "Degenerate-Converge"), ("2610.09981", "Routing-Meta-Leak"),
    ("2609.34712", "RSI-Router"), ("2609.37362", "RouteFM"),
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


def query_ids(id_list):
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({
        "id_list": ",".join(id_list), "max_results": len(id_list)})
    xml = fetch(url)
    if xml is None:
        return {}
    root = ET.fromstring(xml)
    got = {}
    for entry in root.findall("atom:entry", NS):
        aid = (entry.find("atom:id", NS).text or "").rsplit("/abs/", 1)[-1]
        # 去 v 后缀统一比较
        base = aid.split("v")[0]
        title = " ".join((entry.find("atom:title", NS).text or "").split())
        published = (entry.find("atom:published", NS).text or "")[:10]
        got[base] = (title, published)
    return got


def main():
    import os
    os.makedirs("data", exist_ok=True)
    ids = [i for i, _ in SEED]
    got = query_ids(ids)
    resolved, missing = [], []
    for aid, label in SEED:
        base = aid.split("v")[0]
        if base in got:
            title, pub = got[base]
            resolved.append((aid, label, title, pub))
        else:
            missing.append((aid, label))
    print(f"解析成功 {len(resolved)} / {len(SEED)}")
    print("\n== 解析成功 ==")
    for aid, label, title, pub in sorted(resolved, key=lambda x: x[3]):
        print(f"  {aid}  {label:18s} {pub}  {title[:80]}")
    print("\n== 解析失败（编号待查/可能不存在）==")
    for aid, label in missing:
        print(f"  {aid}  {label}")
    Path("data/seed_verify.json").write_text(json.dumps(
        {"resolved": [r[:3] for r in resolved], "missing": missing},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[保存] data/seed_verify.json")


if __name__ == "__main__":
    main()