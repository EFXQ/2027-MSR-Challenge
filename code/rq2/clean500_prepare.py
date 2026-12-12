"""clean500：只用 description ≤500 的 skill 重建 RQ2 条件（repo、random、crowded）。

条件：repo≤500、random10、crowded10、random200、crowded200（全部条目 ≤500，DSH 无截断）。
输出到 clean500_run/：catalogs_{cond}.jsonl、tasks_{cond}.jsonl、targets.csv 等。
"""
from __future__ import annotations

import glob
import json
import os
import posixpath
import random
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

W = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
SRC = os.path.join(W, "leq500_run")
OUT = os.path.join(W, "clean500_run")
ART = r"D:\datasets\gitskills\data\artifacts"
POOL = os.path.join(W, "task6_inputs", "candidate_pool.parquet")
SEED = 20261205
WS = re.compile(r"\s+")


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def js_len(s):
    return len(s.encode("utf-16-le")) // 2


def main():
    os.makedirs(OUT, exist_ok=True)
    tgt = pd.read_csv(os.path.join(SRC, "targets_600.csv"))
    meta = {r["content_hash"]: r for r in jl(os.path.join(SRC, "targets_meta.jsonl"))}
    bodies = {r["content_hash"]: r for r in jl(os.path.join(SRC, "targets_bodies.jsonl"))}
    target_ids = tgt.content_hash.tolist()

    # 合规英文内容与长度（用于 repo peers）
    sub = pd.read_parquet(os.path.join(W, "three_way_subset.parquet"),
                          columns=["content_hash", "name", "description", "is_english"])
    sub = sub[sub.is_english == 1].copy()
    sub["dlen"] = sub.description.fillna("").map(lambda s: js_len(WS.sub(" ", str(s)).strip()))
    ok500 = sub[sub.dlen <= 500].set_index("content_hash")

    # repo -> ≤500 skills
    repos = set(tgt.repo)
    repo_map = {}
    for p in sorted(glob.glob(os.path.join(ART, "*.parquet"))):
        df = pd.read_parquet(p, columns=["file_sha", "repo_full_name"],
                             filters=[("repo_full_name", "in", list(repos))])
        for h, r in zip(df.file_sha.tolist(), df.repo_full_name.tolist()):
            if h in ok500.index:
                repo_map.setdefault(r, set()).add(h)
    print("repo map:", len(repo_map), "median peers:", int(np.median([len(v) for v in repo_map.values()])))

    def mk_entries(peer_hashes, h):
        entries = [{"content_hash": h, "name": meta[h]["name"], "description": meta[h]["description"]}]
        for p in peer_hashes:
            row = ok500.loc[p]
            entries.append({"content_hash": p, "name": str(row["name"]), "description": str(row["description"])})
        rng = random.Random(f"{SEED}|{h}")
        rng.shuffle(entries)
        pos = [e["content_hash"] for e in entries].index(h) + 1
        return entries, pos

    # ---------- repo 条件 ----------
    cats = {}
    repo_rows = []
    for h in target_ids:
        peers = sorted(repo_map.get(tgt.set_index("content_hash").loc[h, "repo"], set()) - {h})[:19]
        if len(peers) < 1:
            continue
        entries, pos = mk_entries(peers, h)
        cats.setdefault("repo", []).append({"content_hash": h, "n_candidates": len(entries),
                                            "target_position": pos, "entries": entries})
        repo_rows.append(h)
    print("repo catalogs:", len(cats.get("repo", [])))

    # ---------- 候选池（≤500）与 TF-IDF ----------
    pool = pd.read_parquet(POOL, columns=["content_hash", "name", "description"])
    pool["dlen"] = pool.description.fillna("").map(lambda s: js_len(WS.sub(" ", str(s)).strip()))
    pool = pool[pool.dlen <= 500].drop_duplicates("content_hash").reset_index(drop=True)
    ids = pool.content_hash.tolist()
    names = pool.name.tolist()
    desc = pool.description.tolist()
    print("pool ≤500:", len(pool))
    vec = TfidfVectorizer(token_pattern=r"[a-z0-9]{3,}", stop_words="english")
    X = vec.fit_transform(desc)
    idx = {h: i for i, h in enumerate(ids)}
    keep_targets = [h for h in target_ids if h in idx]

    for k in (10, 200):
        Xt = X[[idx[h] for h in keep_targets]]
        S = (Xt @ X.T).toarray()
        for row_i, h in enumerate(keep_targets):
            s = S[row_i]
            s[idx[h]] = -1
            order = np.argsort(-s)
            top = order[: k - 1].tolist()
            # crowded
            entries = [{"content_hash": h, "name": names[idx[h]], "description": desc[idx[h]]}]
            for j in top:
                entries.append({"content_hash": ids[j], "name": names[j], "description": desc[j]})
            rng = random.Random(f"{SEED}|{h}|{k}|crowded")
            rng.shuffle(entries)
            cats.setdefault(f"crowded{k}", []).append(
                {"content_hash": h, "n_candidates": len(entries),
                 "target_position": [e["content_hash"] for e in entries].index(h) + 1, "entries": entries})
            # random
            rnd = random.Random(f"{SEED}|{h}|{k}|random")
            picks = rnd.sample([j for j in range(len(ids)) if j != idx[h]], k - 1)
            entries = [{"content_hash": h, "name": names[idx[h]], "description": desc[idx[h]]}]
            for j in picks:
                entries.append({"content_hash": ids[j], "name": names[j], "description": desc[j]})
            rng = random.Random(f"{SEED}|{h}|{k}|random-shuffle")
            rng.shuffle(entries)
            cats.setdefault(f"random{k}", []).append(
                {"content_hash": h, "n_candidates": len(entries),
                 "target_position": [e["content_hash"] for e in entries].index(h) + 1, "entries": entries})

    # ---------- 写 catalogs 与 tasks ----------
    queries = {r["content_hash"]: r for r in jl(os.path.join(SRC, "queries_frozen.jsonl"))}
    summary = {}
    for cond, rows in cats.items():
        with open(os.path.join(OUT, f"catalogs_{cond}.jsonl"), "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        tasks = []
        for r in rows:
            h = r["content_hash"]
            q = queries.get(h)
            if not q:
                continue
            cat = "\n".join(f"- {e['name']}: {e['description']}" for e in r["entries"])
            system = ("You are an AI coding agent. The following skills are available in your skill catalog. "
                      "Each entry shows the skill name and its description.\n\n"
                      f"<available_skills>\n{cat}\n</available_skills>\n\n"
                      "When a skill from the catalog fits the user's request, you should use it. "
                      "The catalog descriptions are the only way you learn when a skill applies.")
            user = (f"{q['query']}\n\nWhich skill from the catalog would you use for this request? "
                    "Reply with the skill name exactly as listed, and nothing else. "
                    "If no listed skill applies, reply with: none")
            tasks.append({"task_id": f"{h}|{cond}|{r['n_candidates']}|dsh", "content_hash": h,
                          "condition": cond, "n_candidates": r["n_candidates"],
                          "target_position": r["target_position"], "renderer": "dsh",
                          "target_name": meta[h]["name"], "query": q["query"],
                          "system": system, "user": user})
        with open(os.path.join(OUT, f"tasks_{cond}.jsonl"), "w", encoding="utf-8") as fh:
            for t in tasks:
                fh.write(json.dumps(t, ensure_ascii=False) + "\n")
        summary[cond] = {"catalogs": len(rows), "tasks": len(tasks)}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    pd.DataFrame({"content_hash": target_ids}).merge(tgt, on="content_hash").to_csv(
        os.path.join(OUT, "targets.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
