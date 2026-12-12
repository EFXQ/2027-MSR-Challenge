"""按新方案（仓库内竞争 + 每 skill 一条 query）构造 600 个 target 的测试集。

输出（task5_run/）：
  targets_600.csv         content_hash, quadrant, repo, repo_size, query_type, n_candidates, target_position
  catalogs_600.jsonl      content_hash, repo, n_candidates, target_position, competitors[{name,description,content_hash,body}]
  targets_bodies.jsonl    content_hash, name, body        （写 query 用：只有正文）
  targets_meta.jsonl      content_hash, name, description（建任务用：目标描述）
说明：竞争 peer 只取「英文 + 三方合规」的 skill；上限 20（target + 19）。
"""
from __future__ import annotations

import glob
import json
import os
import random
from collections import defaultdict

import pandas as pd

HERE = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
OUT = os.path.join(HERE, "task5_run")
ART = r"D:\datasets\gitskills\data\artifacts"
SEED = 20261201
PER_Q = 150
TYPES = ["explicit", "implicit", "terse"]


def main():
    os.makedirs(OUT, exist_ok=True)
    comp = pd.read_csv(os.path.join(HERE, "task5_compliant_skills.csv"))
    comp_en = set(comp[(comp.is_english == 1)]["content_hash"])
    avail = pd.read_parquet(os.path.join(HERE, "task5_available_targets.parquet"))
    print(f"available={len(avail):,} compliant_en={len(comp_en):,}")

    # 1) 抽 600 个 target：四象限各 150（按 content_hash 去重，避免同一内容出现在多个仓库被重复抽到）
    picks, used = [], set()
    for i, q in enumerate(["S1_and_S2", "S1_only", "S2_only", "neither"]):
        g = avail[avail.quadrant == q].sample(frac=1, random_state=SEED + i)
        keep = g[~g.content_hash.duplicated() & ~g.content_hash.isin(used)].head(PER_Q)
        used |= set(keep.content_hash)
        picks.append(keep)
    tgt = pd.concat(picks).reset_index(drop=True)
    print("targets:", tgt.groupby("quadrant").size().to_dict(), f"unique={tgt.content_hash.nunique()}")
    repos = set(tgt.repo)

    # 2) repo -> 英文合规 skill 集合
    repo_map = defaultdict(set)
    for i, p in enumerate(sorted(glob.glob(os.path.join(ART, "*.parquet")))):
        df = pd.read_parquet(p, columns=["file_sha", "repo_full_name"],
                             filters=[("repo_full_name", "in", sorted(repos))])
        for h, r in zip(df.file_sha.tolist(), df.repo_full_name.tolist()):
            if h in comp_en:
                repo_map[r].add(h)
        print(f"  scan {i+1}", flush=True) if (i + 1) % 10 == 0 else None
    print("repos mapped:", len(repo_map))

    # 3) 每个 target 的 catalog
    rows, cat_rows = [], []
    need = set(tgt.content_hash)
    for r in tgt.itertuples(index=False):
        peers = sorted(repo_map.get(r.repo, set()) - {r.content_hash})
        truncated = len(peers) > 19
        peers = peers[:19]
        entries = [r.content_hash] + peers
        rng = random.Random(f"{SEED}|{r.content_hash}")
        rng.shuffle(entries)
        pos = entries.index(r.content_hash) + 1
        qtype = TYPES[(hash(r.content_hash) % 3)]
        rows.append({"content_hash": r.content_hash, "quadrant": r.quadrant, "repo": r.repo,
                     "repo_size": int(r.repo_size), "query_type": qtype,
                     "n_candidates": len(entries), "target_position": pos,
                     "truncated": int(truncated)})
        cat_rows.append({"content_hash": r.content_hash, "repo": r.repo,
                         "n_candidates": len(entries), "target_position": pos,
                         "order": entries})
        need |= set(peers)
    tdf = pd.DataFrame(rows)
    # 类型在象限内均衡：每个象限 150 个里 50/50/50（按 hash 排序轮转）
    tdf["query_type"] = ""
    for q, g in tdf.groupby("quadrant"):
        g = g.sort_values("content_hash")
        for i, idx in enumerate(g.index):
            tdf.loc[idx, "query_type"] = TYPES[i % 3]
    print("query_type:", tdf.query_type.value_counts().to_dict())
    print("|C| 分布:", tdf.n_candidates.value_counts().sort_index().head(10).to_dict())
    print("target_position 均值:", round(tdf.target_position.mean(), 2))

    # 4) 取 metadata + body
    meta = {}
    parts = sorted(glob.glob(os.path.join(ART, "*.parquet")))
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    need_list = sorted(need)
    for i, p in enumerate(parts):
        table = pq.read_table(p, columns=["file_sha", "name", "description", "content"],
                              filters=[("dedup_primary", "=", 1), ("file_sha", "in", need_list)])
        if not len(table):
            continue
        for h, n, d, c in zip(*(table.column(k).to_pylist() for k in range(4))):
            if h in meta:
                continue
            content = c if isinstance(c, str) else ""
            lines = content.lstrip("\ufeff").splitlines(keepends=True)
            body = content
            if lines and lines[0].strip() == "---":
                for j, ln in enumerate(lines[1:], 1):
                    if ln.rstrip() in ("---", "..."):
                        body = "".join(lines[j + 1:]).strip()
                        break
            meta[h] = {"name": n or "", "description": d or "", "body": body}
        print(f"  meta {i+1}/{len(parts)} got={len(meta)}", flush=True)

    tdf.to_csv(os.path.join(OUT, "targets_600.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT, "targets_bodies.jsonl"), "w", encoding="utf-8") as fh:
        for r in tdf.sort_values(["quadrant", "content_hash"]).itertuples(index=False):
            m = meta.get(r.content_hash, {})
            fh.write(json.dumps({"content_hash": r.content_hash, "name": m.get("name", ""),
                                 "body": m.get("body", "")[:4000]}, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "targets_meta.jsonl"), "w", encoding="utf-8") as fh:
        for r in tdf.itertuples(index=False):
            m = meta.get(r.content_hash, {})
            fh.write(json.dumps({"content_hash": r.content_hash, "name": m.get("name", ""),
                                 "description": m.get("description", "")}, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "catalogs_600.jsonl"), "w", encoding="utf-8") as fh:
        for r, c in zip(rows, cat_rows):
            comps = []
            for h in c["order"]:
                if h == r["content_hash"]:
                    continue
                m = meta.get(h, {})
                comps.append({"content_hash": h, "name": m.get("name", ""),
                              "description": m.get("description", ""),
                              "body": m.get("body", "")[:1500]})
            fh.write(json.dumps({"content_hash": r["content_hash"], "repo": r["repo"],
                                 "n_candidates": c["n_candidates"],
                                 "target_position": c["target_position"],
                                 "competitors": comps}, ensure_ascii=False) + "\n")
    missing = [h for h in need if h not in meta]
    print(f"wrote task5_run/ ; missing meta={len(missing)}")
    if missing:
        print("  missing sample:", missing[:5])


if __name__ == "__main__":
    main()
