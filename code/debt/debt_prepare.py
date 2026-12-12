# -*- coding: utf-8 -*-
"""为债务测试集解析正文/描述/repo，并构造 repo/domain/random/crowded 四种目录（各 10 个）。"""
import glob
import json
import os
import random
import re

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer

W = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
ART = r"D:\datasets\gitskills\data\artifacts"
OUT = os.path.join(W, "debt_run")
POOL = os.path.join(W, "task6_inputs", "candidate_pool.parquet")
SEED = 20261207
WS = re.compile(r"\s+")
FM = re.compile(r"^\ufeff?---\s*\n(.*?)\n---\s*\n?(.*)$", re.S)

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


def domain_of(desc, min_hits=2):
    d = str(desc).lower()
    best, bc = None, 0
    for dom, kws in DOMAINS.items():
        c = sum(1 for k in kws if k in d)
        if c > bc:
            best, bc = dom, c
    return (best if bc >= min_hits else None), bc


def parse(content):
    text = str(content or "")
    m = FM.match(text)
    if not m:
        return None, None, text
    fm, body = m.group(1), m.group(2)
    name = desc = None
    try:
        y = yaml.safe_load(fm)
        if isinstance(y, dict):
            name = str(y.get("name") or "").strip() or None
            desc = str(y.get("description") or "").strip() or None
    except Exception:  # noqa: BLE001
        pass
    if desc is None:
        mm = re.search(r"^description:\s*(.+)$", fm, re.M)
        if mm:
            desc = mm.group(1).strip().strip("'\"")
    if name is None:
        mm = re.search(r"^name:\s*(.+)$", fm, re.M)
        if mm:
            name = mm.group(1).strip().strip("'\"")
    return name, desc, body


def read_content(hashes):
    out = {}
    hs = sorted(set(hashes))
    for p in sorted(glob.glob(os.path.join(ART, "*.parquet"))):
        df = pd.read_parquet(p, columns=["file_sha", "repo_full_name", "content"],
                             filters=[("file_sha", "in", hs)])
        for h, r, c in zip(df.file_sha.tolist(), df.repo_full_name.tolist(), df.content.tolist()):
            if h not in out:
                out[h] = (r, c)
    return out


def main():
    tgt = pd.read_csv(os.path.join(OUT, "targets.csv"))
    # 目标内容
    rows = read_content(tgt.content_hash.tolist())
    meta = []
    for r in tgt.itertuples(index=False):
        if r.content_hash not in rows:
            continue
        repo, content = rows[r.content_hash]
        name, desc, body = parse(content)
        name = name or r.name
        if not desc or not body.strip():
            continue
        meta.append({"content_hash": r.content_hash, "D": int(r.D), "repo": repo, "name": name,
                     "description": WS.sub(" ", desc).strip(), "body": body})
    m = pd.DataFrame(meta).drop_duplicates("content_hash")
    print("targets with meta", len(m), m.D.value_counts().sort_index().to_dict())
    m.to_json(os.path.join(OUT, "targets_meta.jsonl"), orient="records", lines=True, force_ascii=False)

    pool = pd.read_parquet(POOL, columns=["content_hash", "name", "description"]).drop_duplicates("content_hash").reset_index(drop=True)
    ids, names, descs = pool.content_hash.tolist(), pool.name.tolist(), pool.description.tolist()
    pid = {h: i for i, h in enumerate(ids)}
    doms = [domain_of(d, 2)[0] for d in descs]
    pool["domain"] = doms
    bydom = {d: g for d, g in pool.groupby("domain") if d}
    vec = TfidfVectorizer(token_pattern=r"[a-z0-9]{3,}", stop_words="english")
    X = vec.fit_transform(descs)

    # repo 邻居：先拿目标 repo 的所有 hash，再选 9 个解析
    repos = set(m.repo.tolist())
    repo_hashes = {}
    for p in sorted(glob.glob(os.path.join(ART, "*.parquet"))):
        df = pd.read_parquet(p, columns=["file_sha", "repo_full_name"],
                             filters=[("repo_full_name", "in", list(repos))])
        for h, r in zip(df.file_sha.tolist(), df.repo_full_name.tolist()):
            lst = repo_hashes.setdefault(r, [])
            if len(lst) < 40:
                lst.append(h)
    need = {h for lst in repo_hashes.values() for h in lst}
    peer_rows = read_content(need)

    out = []
    for r in m.itertuples(index=False):
        h = r.content_hash
        entries = [{"content_hash": h, "name": r.name, "description": r.description}]
        # repo
        peers = [x for x in repo_hashes.get(r.repo, []) if x != h]
        random.Random(f"{SEED}|repo|{h}").shuffle(peers)
        got = []
        for x in peers:
            if len(got) == 9:
                break
            if x in peer_rows:
                nm, ds, _ = parse(peer_rows[x][1])
                if nm and ds:
                    got.append({"content_hash": x, "name": nm, "description": WS.sub(" ", ds).strip()})
        repo_entries = entries + got
        rng = random.Random(f"{SEED}|{h}|repo")
        rng.shuffle(repo_entries)
        out.append({"condition": "repo", "content_hash": h, "entries": repo_entries,
                    "target_position": [e["content_hash"] for e in repo_entries].index(h) + 1})

        # random
        rng = random.Random(f"{SEED}|{h}|random")
        picks = rng.sample([j for j in range(len(ids)) if ids[j] != h], 9)
        ent = entries + [{"content_hash": ids[j], "name": names[j], "description": descs[j]} for j in picks]
        rng.shuffle(ent)
        out.append({"condition": "random", "content_hash": h, "entries": ent,
                    "target_position": [e["content_hash"] for e in ent].index(h) + 1})

        # crowded
        if h in pid:
            s = (X[pid[h]] @ X.T).toarray()[0]
            s[pid[h]] = -1
            picks = np.argsort(-s)[:9].tolist()
        else:
            rng = random.Random(f"{SEED}|{h}|crowded")
            picks = rng.sample([j for j in range(len(ids)) if ids[j] != h], 9)
        ent = entries + [{"content_hash": ids[j], "name": names[j], "description": descs[j]} for j in picks]
        rng = random.Random(f"{SEED}|{h}|crowded")
        rng.shuffle(ent)
        out.append({"condition": "crowded", "content_hash": h, "entries": ent,
                    "target_position": [e["content_hash"] for e in ent].index(h) + 1})

        # domain
        dom, _ = domain_of(r.description, 1)
        if dom and dom in bydom:
            g = bydom[dom]
            g = g[g.content_hash != h]
            picks = g.sample(n=min(9, len(g)), random_state=SEED).content_hash.tolist()
            ent = entries + [{"content_hash": x, "name": names[pid[x]], "description": descs[pid[x]]} for x in picks]
            rng = random.Random(f"{SEED}|{h}|domain")
            rng.shuffle(ent)
            out.append({"condition": "domain", "content_hash": h, "entries": ent,
                        "target_position": [e["content_hash"] for e in ent].index(h) + 1})

    with open(os.path.join(OUT, "catalogs.jsonl"), "w", encoding="utf-8") as fh:
        for x in out:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("catalogs", len(out))
    for c in ["repo", "domain", "random", "crowded"]:
        sizes = [len(x["entries"]) for x in out if x["condition"] == c]
        print(c, len(sizes), "median |C|", int(np.median(sizes)) if sizes else 0)


if __name__ == "__main__":
    main()
