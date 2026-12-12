"""domain catalog 实验：按领域（跨仓库）组目录，测试 baseline 路由。

输出：domain_run/
  targets_600.csv         content_hash, quadrant, domain, repo, query_type, n_candidates, target_position
  catalogs_600.jsonl      content_hash, domain, repo, n_candidates, target_position, competitors[]
  targets_bodies.jsonl    content_hash, name, body
  targets_meta.jsonl      content_hash, name, description
"""
from __future__ import annotations

import glob
import json
import os
import random
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import pyarrow.parquet as pq

HERE = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
OUT = os.path.join(HERE, "domain_run")
ART = r"D:\datasets\gitskills\data\artifacts"
SEED = 20261202
PER_Q = 80
TYPES = ["explicit", "implicit", "terse"]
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


def _scan_bodies(job):
    part, want = job
    t = pq.read_table(part, columns=["file_sha", "content"],
                      filters=[("dedup_primary", "=", 1), ("file_sha", "in", sorted(want))])
    out = []
    for h, c in zip(t.column(0).to_pylist(), t.column(1).to_pylist()):
        content = c if isinstance(c, str) else ""
        lines = content.lstrip("\ufeff").splitlines(keepends=True)
        body = content
        if lines and lines[0].strip() == "---":
            for j, ln in enumerate(lines[1:], 1):
                if ln.rstrip() in ("---", "..."):
                    body = "".join(lines[j + 1:]).strip()
                    break
        out.append((h, body))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    sub = pd.read_parquet(os.path.join(HERE, "three_way_subset.parquet"),
                          columns=["content_hash", "name", "description", "is_english", "S1", "S2"])
    sub = sub[(sub.is_english == 1) & sub.name.notna()].reset_index(drop=True)
    sub["quadrant"] = "neither"
    sub.loc[(sub.S1 == 1) & (sub.S2 == 0), "quadrant"] = "S1_only"
    sub.loc[(sub.S1 == 0) & (sub.S2 == 1), "quadrant"] = "S2_only"
    sub.loc[(sub.S1 == 1) & (sub.S2 == 1), "quadrant"] = "S1_and_S2"
    desc = sub.description.fillna("").str.lower()
    H = pd.DataFrame({d: desc.map(lambda s, p=re.compile("|".join(re.escape(k) for k in kws)):
                                  len(set(p.findall(s))))
                      for d, kws in DOMAINS.items()})
    sub["domain"] = H.idxmax(axis=1)
    sub.loc[H.max(axis=1) < 2, "domain"] = None
    sub = sub[sub.domain.notna()].reset_index(drop=True)
    print("domain skills:", len(sub), "|", sub.domain.value_counts().head(5).to_dict())

    need = set(sub.content_hash)
    h2repo = defaultdict(set)
    for i, p in enumerate(sorted(glob.glob(os.path.join(ART, "*.parquet")))):
        df = pd.read_parquet(p, columns=["file_sha", "repo_full_name"])
        df = df[df.file_sha.isin(need)]
        for h, r in zip(df.file_sha.tolist(), df.repo_full_name.tolist()):
            h2repo[h].add(r)
        if (i + 1) % 10 == 0:
            print(f"  repo scan {i+1}", flush=True)
    sub["repos"] = sub.content_hash.map(lambda h: sorted(h2repo.get(h, ())))
    sub = sub[sub.repos.map(len) > 0].reset_index(drop=True)
    print("with repo:", len(sub))
    bydom = {d: g for d, g in sub.groupby("domain")}
    order = sorted(bydom, key=lambda d: -len(bydom[d]))

    # 每个象限抽 80：领域轮转，每领域每象限最多 6 个
    chosen = {q: [] for q in ["S1_and_S2", "S1_only", "S2_only", "neither"]}
    for q in chosen:
        pool = {d: bydom[d][bydom[d].quadrant == q].sample(frac=1, random_state=SEED)
                for d in order if len(bydom[d][bydom[d].quadrant == q]) > 0}
        used = defaultdict(int)
        changed = True
        while changed and len(chosen[q]) < PER_Q:
            changed = False
            for d in order:
                if len(chosen[q]) >= PER_Q:
                    break
                if used[d] >= 6 or d not in pool or used[d] >= len(pool[d]):
                    continue
                chosen[q].append(pool[d].iloc[used[d]])
                used[d] += 1
                changed = True
    tgt = pd.concat([pd.DataFrame(chosen[q]) for q in chosen], ignore_index=True)
    tgt["query_type"] = ""
    for q, g in tgt.groupby("quadrant"):
        for i, idx in enumerate(g.sort_values("content_hash").index):
            tgt.loc[idx, "query_type"] = TYPES[i % 3]
    print("targets:", tgt.groupby("quadrant").size().to_dict(),
          "| types:", tgt.query_type.value_counts().to_dict())

    rows, cats, need2 = [], [], set(tgt.content_hash)
    for r in tgt.itertuples(index=False):
        pool = bydom[r.domain].drop_duplicates("content_hash")
        pool = pool[pool.content_hash != r.content_hash].sample(
            frac=1, random_state=(hash(r.content_hash) % 100000) + SEED)
        peers, used_repo = [], set(r.repos)
        for x in pool.itertuples(index=False):
            if len(peers) == 9:
                break
            if not x.repos or used_repo & set(x.repos):
                continue
            peers.append(x)
            used_repo |= set(x.repos)
        if len(peers) < 9:
            continue
        entries = [(r.content_hash, r.name, r.description)] + \
                  [(p.content_hash, p.name, p.description) for p in peers]
        rng = random.Random(f"{SEED}|{r.content_hash}")
        rng.shuffle(entries)
        pos = [e[0] for e in entries].index(r.content_hash) + 1
        rows.append({"content_hash": r.content_hash, "quadrant": r.quadrant, "domain": r.domain,
                     "repo": r.repos[0], "query_type": r.query_type, "n_candidates": 10,
                     "target_position": pos})
        cats.append({"content_hash": r.content_hash, "domain": r.domain, "repo": r.repos[0],
                     "n_candidates": 10, "target_position": pos,
                     "order": [e[0] for e in entries]})
        need2 |= {e[0] for e in entries}
    tdf = pd.DataFrame(rows)
    print("built catalogs:", len(tdf), tdf.groupby("quadrant").size().to_dict())
    tdf.to_csv(os.path.join(OUT, "targets_600.csv"), index=False, encoding="utf-8-sig")

    m = sub.set_index("content_hash")[["name", "description"]]
    meta = m.reindex(sorted(need2)).dropna()
    meta.reset_index().rename(columns={"index": "content_hash"}).to_json(
        os.path.join(OUT, "targets_meta.jsonl"), orient="records", lines=True, force_ascii=False)
    print("meta:", len(meta), "| need bodies:", len(need2))

    parts = sorted(glob.glob(os.path.join(ART, "*.parquet")))
    bodies = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for got in ex.map(_scan_bodies, [(p, need2) for p in parts]):
            for h, b in got:
                bodies[h] = b
    print("bodies:", len(bodies), "/", len(need2))

    with open(os.path.join(OUT, "targets_bodies.jsonl"), "w", encoding="utf-8") as fh:
        for r in tdf.itertuples(index=False):
            row = meta.loc[r.content_hash] if r.content_hash in meta.index else None
            fh.write(json.dumps({"content_hash": r.content_hash,
                                 "name": row["name"] if row is not None else "",
                                 "body": bodies.get(r.content_hash, "")[:4000]}, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "catalogs_600.jsonl"), "w", encoding="utf-8") as fh:
        for c in cats:
            comps = []
            for h in c["order"]:
                if h == c["content_hash"]:
                    continue
                row = meta.loc[h] if h in meta.index else None
                comps.append({"content_hash": h,
                              "name": row["name"] if row is not None else "",
                              "description": row["description"] if row is not None else "",
                              "body": bodies.get(h, "")[:1500]})
            fh.write(json.dumps({**c, "competitors": comps}, ensure_ascii=False) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
