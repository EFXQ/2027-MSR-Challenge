"""把 task5_run 的 catalogs + 冻结 query 组装成路由任务（claude 渲染，目录顺序已打乱）。"""
from __future__ import annotations

import json
import os
import re

HERE = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
RUN = os.path.join(HERE, "task5_run")
WS = re.compile(r"\s+")


def js_len(s):
    return len(s) if s.isascii() else len(s.encode("utf-16-le")) // 2


def js_trunc(s, cap):
    if js_len(s) <= cap:
        return s
    return s.encode("utf-16-le")[: (cap - 3) * 2].decode("utf-16-le", errors="ignore") + "..."


def render(name, desc, renderer="claude"):
    d = js_trunc(WS.sub(" ", desc).strip(), 500) if renderer == "dsh" else js_trunc(desc, 1536)
    return f"- {name}: {d}"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--descriptions", default="", help="JSONL: content_hash, description（改写版）")
    ap.add_argument("--out", default=os.path.join(RUN, "tasks_baseline.jsonl"))
    ap.add_argument("--renderer", default="claude", choices=["claude", "dsh"])
    args = ap.parse_args()
    over = {}
    if args.descriptions:
        over = {json.loads(l)["content_hash"]: json.loads(l)["description"]
                for l in open(args.descriptions, encoding="utf-8") if l.strip()}
    cats = {json.loads(l)["content_hash"]: json.loads(l)
            for l in open(os.path.join(RUN, "catalogs_600.jsonl"), encoding="utf-8")}
    meta = {json.loads(l)["content_hash"]: json.loads(l)
            for l in open(os.path.join(RUN, "targets_meta.jsonl"), encoding="utf-8")}
    queries = [json.loads(l) for l in open(os.path.join(RUN, "queries_frozen.jsonl"), encoding="utf-8")]

    tasks = []
    for q in queries:
        h = q["content_hash"]
        c = cats[h]
        tm = meta[h]
        entries = [(x["name"], x["description"]) for x in c["competitors"]]
        entries.insert(c["target_position"] - 1, (tm["name"], over.get(h, tm["description"])))
        cat = "\n".join(render(n, d, args.renderer) for n, d in entries)
        system = ("You are an AI coding agent. The following skills are available in your skill catalog. "
                  "Each entry shows the skill name and its description.\n\n"
                  f"<available_skills>\n{cat}\n</available_skills>\n\n"
                  "When a skill from the catalog fits the user's request, you should use it. "
                  "The catalog descriptions are the only way you learn when a skill applies.")
        user = (f"{q['query']}\n\nWhich skill from the catalog would you use for this request? "
                "Reply with the skill name exactly as listed, and nothing else. "
                "If no listed skill applies, reply with: none")
        tasks.append({"task_id": f"{h}|{q['query_type']}|{c['n_candidates']}|{args.renderer}",
                      "content_hash": h, "query_type": q["query_type"],
                      "n_candidates": c["n_candidates"], "target_position": c["target_position"],
                      "renderer": args.renderer, "target_name": tm["name"], "repo": c["repo"],
                      "query": q["query"], "system": system, "user": user})
    out = args.out
    with open(out, "w", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"tasks={len(tasks)} -> {out}")


if __name__ == "__main__":
    main()
