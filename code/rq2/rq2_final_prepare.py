"""RQ2 最终四条件 × 两渲染：用第一次的 600 target + 冻结 query，构造任务。

条件：repo、domain（target 有 ≥1 个领域词时）、random10、crowded10。
渲染：claude（1,536）、dsh（500）。
"""
from __future__ import annotations

import glob
import gzip
import json
import os
import random
import re

import pandas as pd

W = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
OUT = os.path.join(W, "rq2_final")
ART = r"D:\datasets\gitskills\data\artifacts"
POOL = os.path.join(W, "task6_inputs", "candidate_pool.parquet")
T6CAT = r"D:\System\File\deepseek-harness\default-workspace\received\任务6\任务6_实验输出\catalogs"
WS = re.compile(r"\s+")

DOMAINS = {
    "jira_atlassian": ["jira", "atlassian", "confluence", "jql", "sprint", "bitbucket"],
    "pdf_docs": ["pdf", "ocr", "document", "docx", "form", "tesseract", "scan"],
    "testing_qa": ["test", "testing", "pytest", "jest", "cypress", "playwright", "qa", "coverage"],
    "azure_cloud": ["azure", "bicep", "arm template", "aws", "gcp", "cloud", "kubernetes", "terraform"],
    "git_github": ["git", "github", "commit", "branch", "pull request", "merge", "rebase"],
    "docker_k8s": ["docker", "kubernetes", "k8s", "container", "helm", "pod", "deployment"],
    "mobile_flutter": ["flutter", "dart", "android", "ios", "react native", "swift", "kotlin"],
    "data_sql": ["sql", "database", "postgres", "mysql", "sqlite", "duckdb", "dataframe", "pandas"],
    "frontend_ui": ["react", "vue", "css", "tailwind", "component", "frontend", "next.js", "svelte"],
    "knowledge_notes": ["obsidian", "notes", "vault", "wiki", "markdown", "documentation"],
    "office_files": ["excel", "xlsx", "spreadsheet", "powerpoint", "pptx", "word document", "csv"],
    "email_calendar": ["email", "gmail", "outlook", "calendar", "meeting", "invite"],
    "security": ["security", "vulnerability", "secret", "oauth", "cve", "credential", "auth"],
    "api_http": ["api", "rest", "http", "openapi", "endpoint", "graphql", "swagger"],
    "agent_llm": ["agent", "llm", "prompt", "mcp", "model", "embedding", "rag"],
}
SEED = 20261206


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def domain_of(desc, min_hits):
    d = str(desc).lower()
    best, bc = None, 0
    for dom, kws in DOMAINS.items():
        c = sum(1 for k in kws if k in d)
        if c > bc:
            best, bc = dom, c
    return (best if bc >= min_hits else None), bc


def render(name, desc, renderer):
    s = WS.sub(" ", str(desc)).strip()
    raw = s.encode("utf-16-le")
    cap = 500 if renderer == "dsh" else 1536
    if len(raw) > 2 * cap:
        s = raw[: 2 * (cap - 3)].decode("utf-16-le", errors="surrogatepass") + "..."
    return f"- {name}: {s}"


def main():
    os.makedirs(OUT, exist_ok=True)
    tgt = pd.read_csv(os.path.join(W, "task5_run", "targets_600.csv"))
    meta = {r["content_hash"]: r for r in jl(os.path.join(W, "task5_run", "targets_meta.jsonl"))}
    queries = {r["content_hash"]: r for r in jl(os.path.join(W, "task6_inputs", "queries_frozen.jsonl"))}

    # 目标领域（≥1 才会做 domain）
    tgt["domain"] = [domain_of(meta[h]["description"], 1)[0] for h in tgt.content_hash]
    tgt["dhits"] = [domain_of(meta[h]["description"], 1)[1] for h in tgt.content_hash]

    # 领域池（≥2）与 repo 映射
    sub = pd.read_parquet(os.path.join(W, "three_way_subset.parquet"),
                          columns=["content_hash", "name", "description", "is_english"])
    sub = sub[sub.is_english == 1].copy()
    sub["domain"] = [domain_of(d, 2)[0] for d in sub.description]
    dom_pool = sub[sub.domain.notna()].drop_duplicates("content_hash")
    need = set(dom_pool.content_hash)
    h2repo = {}
    for p in sorted(glob.glob(os.path.join(ART, "*.parquet"))):
        df = pd.read_parquet(p, columns=["file_sha", "repo_full_name"])
        df = df[df.file_sha.isin(need)]
        for h, r in zip(df.file_sha.tolist(), df.repo_full_name.tolist()):
            h2repo.setdefault(h, set()).add(r)
    dom_pool["repos"] = dom_pool.content_hash.map(lambda h: sorted(h2repo.get(h, ())))
    dom_pool = dom_pool[dom_pool.repos.map(len) > 0]
    bydom = {d: g for d, g in dom_pool.groupby("domain")}
    print("domain pool:", len(dom_pool), "| targets with domain:", int(tgt.domain.notna().sum()))

    # 目标自己的 repo
    trepo = {}
    for p in sorted(glob.glob(os.path.join(ART, "*.parquet"))):
        df = pd.read_parquet(p, columns=["file_sha", "repo_full_name"],
                             filters=[("file_sha", "in", tgt.content_hash.tolist())])
        for h, r in zip(df.file_sha.tolist(), df.repo_full_name.tolist()):
            trepo.setdefault(h, set()).add(r)

    # repo 目录（task5 已有）
    repo_cats = {r["content_hash"]: r for r in jl(os.path.join(W, "task5_run", "catalogs_600.jsonl"))}
    # random10 / crowded10（Task6 已有，索引到 pool）
    pool = pd.read_parquet(POOL, columns=["content_hash", "name", "description"])
    ids, names, descs = pool.content_hash.tolist(), pool.name.tolist(), pool.description.tolist()
    t6 = {}
    for comp in ["random", "crowded"]:
        with gzip.open(os.path.join(T6CAT, f"10_{comp}.jsonl.gz"), "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                entries = [{"content_hash": ids[j], "name": names[j], "description": descs[j]} for j in r["indices"]]
                t6[f"{comp}10_{r['content_hash']}"] = {"entries": entries,
                                                       "target_position": r["target_position"]}

    conds = {}
    # repo
    conds["repo"] = []
    for h, c in repo_cats.items():
        entries = [{"content_hash": e["content_hash"], "name": e["name"], "description": e["description"]}
                   for e in c["competitors"]]
        entries.insert(c["target_position"] - 1, {"content_hash": h, "name": meta[h]["name"],
                                                  "description": meta[h]["description"]})
        conds["repo"].append({"content_hash": h, "entries": entries, "target_position": c["target_position"]})
    # random10 / crowded10
    for comp in ["random", "crowded"]:
        conds[f"{comp}10"] = []
        for h in tgt.content_hash:
            c = t6.get(f"{comp}10_{h}")
            if c:
                conds[f"{comp}10"].append({"content_hash": h, **c})
    # domain
    conds["domain"] = []
    for r in tgt[tgt.domain.notna()].itertuples(index=False):
        g = bydom.get(r.domain)
        if g is None or len(g) < 2:
            continue
        pool_rows = g[g.content_hash != r.content_hash].sample(frac=1, random_state=SEED)
        peers, used = [], set(trepo.get(r.content_hash, set()))
        for x in pool_rows.itertuples(index=False):
            if len(peers) == 9:
                break
            if not x.repos or used & set(x.repos):
                continue
            peers.append(x)
            used |= set(x.repos)
        if len(peers) < 3:
            continue
        entries = [{"content_hash": r.content_hash, "name": meta[r.content_hash]["name"],
                    "description": meta[r.content_hash]["description"]}] + \
                  [{"content_hash": x.content_hash, "name": x.name, "description": x.description} for x in peers]
        rng = random.Random(f"{SEED}|{r.content_hash}")
        rng.shuffle(entries)
        pos = [e["content_hash"] for e in entries].index(r.content_hash) + 1
        conds["domain"].append({"content_hash": r.content_hash, "entries": entries, "target_position": pos})

    # 写 catalogs + tasks（两种渲染）
    for cond, rows in conds.items():
        with open(os.path.join(OUT, f"catalogs_{cond}.jsonl"), "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        for renderer in ["claude", "dsh"]:
            tasks = []
            for r in rows:
                h = r["content_hash"]
                q = queries.get(h)
                if not q:
                    continue
                cat = "\n".join(render(e["name"], e["description"], renderer) for e in r["entries"])
                system = ("You are an AI coding agent. The following skills are available in your skill catalog. "
                          "Each entry shows the skill name and its description.\n\n"
                          f"<available_skills>\n{cat}\n</available_skills>\n\n"
                          "When a skill from the catalog fits the user's request, you should use it. "
                          "The catalog descriptions are the only way you learn when a skill applies.")
                user = (f"{q['query']}\n\nWhich skill from the catalog would you use for this request? "
                        "Reply with the skill name exactly as listed, and nothing else. "
                        "If no listed skill applies, reply with: none")
                tasks.append({"task_id": f"{h}|{cond}|{len(r['entries'])}|{renderer}", "content_hash": h,
                              "condition": cond, "renderer": renderer, "query_type": q["query_type"],
                              "n_candidates": len(r["entries"]), "target_position": r["target_position"],
                              "target_name": meta[h]["name"], "query": q["query"],
                              "system": system, "user": user})
            with open(os.path.join(OUT, f"tasks_{cond}_{renderer}.jsonl"), "w", encoding="utf-8") as fh:
                for t in tasks:
                    fh.write(json.dumps(t, ensure_ascii=False) + "\n")
            print(cond, renderer, len(tasks))


if __name__ == "__main__":
    main()
