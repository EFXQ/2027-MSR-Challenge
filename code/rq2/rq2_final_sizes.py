"""为总表扩展 random/crowded：k=20/50/100/200，600 target，两种渲染（deepseek 用）。"""
from __future__ import annotations

import json
import os
import random
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

W = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
OUT = os.path.join(W, "rq2_final_sizes")
POOL = os.path.join(W, "task6_inputs", "candidate_pool.parquet")
WS = re.compile(r"\s+")
SEED_SHUFFLE = 20261203
SIZES = [20, 50, 100, 200]
COMPS = ["random", "crowded"]


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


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

    pool = pd.read_parquet(POOL, columns=["content_hash", "name", "description"]).drop_duplicates("content_hash").reset_index(drop=True)
    ids, names, descs = pool.content_hash.tolist(), pool.name.tolist(), pool.description.tolist()
    idx = {h: i for i, h in enumerate(ids)}
    vec = TfidfVectorizer(token_pattern=r"[a-z0-9]{3,}", stop_words="english")
    X = vec.fit_transform(descs)
    print("pool", len(pool), "targets", len(tgt))

    # 只对 target 行算余弦，分块避免内存爆
    tlist = tgt.content_hash.tolist()
    tops = {}
    for start in range(0, len(tlist), 20):
        chunk = tlist[start:start + 20]
        rows = [idx[h] for h in chunk]
        S = (X[rows] @ X.T).toarray()
        for h, j, s in zip(chunk, rows, S):
            s[j] = -1
            order = np.argsort(-s)[: max(SIZES) - 1].tolist()
            tops[h] = order
    print("cosine done")

    for k in SIZES:
        for comp in COMPS:
            rows = []
            for h in tlist:
                if comp == "crowded":
                    picks = tops[h][: k - 1]
                else:
                    rng = random.Random(f"{SEED_SHUFFLE}|{h}|{k}|random")
                    picks = rng.sample([j for j in range(len(ids)) if j != idx[h]], k - 1)
                entries = [{"content_hash": h, "name": meta[h]["name"], "description": meta[h]["description"]}]
                entries += [{"content_hash": ids[j], "name": names[j], "description": descs[j]} for j in picks]
                rng = random.Random(f"{SEED_SHUFFLE}|{h}|{k}|{comp}")
                rng.shuffle(entries)
                rows.append({"content_hash": h, "entries": entries,
                             "target_position": [e["content_hash"] for e in entries].index(h) + 1})
            with open(os.path.join(OUT, f"catalogs_{comp}{k}.jsonl"), "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            for renderer in ["claude", "dsh"]:
                tasks = []
                for r in rows:
                    h = r["content_hash"]
                    q = queries[h]
                    cat = "\n".join(render(e["name"], e["description"], renderer) for e in r["entries"])
                    system = ("You are an AI coding agent. The following skills are available in your skill catalog. "
                              "Each entry shows the skill name and its description.\n\n"
                              f"<available_skills>\n{cat}\n</available_skills>\n\n"
                              "When a skill from the catalog fits the user's request, you should use it. "
                              "The catalog descriptions are the only way you learn when a skill applies.")
                    user = (f"{q['query']}\n\nWhich skill from the catalog would you use for this request? "
                            "Reply with the skill name exactly as listed, and nothing else. "
                            "If no listed skill applies, reply with: none")
                    tasks.append({"task_id": f"{h}|{comp}{k}|{len(r['entries'])}|{renderer}", "content_hash": h,
                                  "condition": f"{comp}{k}", "renderer": renderer, "query_type": q["query_type"],
                                  "n_candidates": len(r["entries"]), "target_position": r["target_position"],
                                  "target_name": meta[h]["name"], "query": q["query"],
                                  "system": system, "user": user})
                with open(os.path.join(OUT, f"tasks_{comp}{k}_{renderer}.jsonl"), "w", encoding="utf-8") as fh:
                    for t in tasks:
                        fh.write(json.dumps(t, ensure_ascii=False) + "\n")
                print(comp, k, renderer, len(tasks))


if __name__ == "__main__":
    main()
