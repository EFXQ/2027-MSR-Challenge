"""汇总 RQ2 总表：repo/domain + random/crowded 各 size × 两渲染，含 Jaccard。"""
from __future__ import annotations

import json
import math
import os
import re

import numpy as np
import pandas as pd

W = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
R1 = os.path.join(W, "rq2_final")
R2 = os.path.join(W, "rq2_final_sizes")
CONDS = [("repo", R1), ("domain", R1)]
for k in [10, 20, 50, 100, 200]:
    for c in ["random", "crowded"]:
        CONDS.append((f"{c}{k}", R1 if k == 10 else R2))
TOK = re.compile(r"[a-z0-9]{3,}")
try:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as STOP
except Exception:  # noqa: BLE001
    STOP = set()


def jl(p):
    return pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8") if l.strip()])


def toks(s):
    return {t for t in TOK.findall(str(s or "").lower()) if t not in STOP}


def jac(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def main():
    tgt = pd.read_csv(os.path.join(W, "task5_run", "targets_600.csv"))[["content_hash", "quadrant"]]
    rows = []
    for cond, root in CONDS:
        cpath = os.path.join(root, f"catalogs_{cond}.jsonl")
        if not os.path.exists(cpath):
            print("missing catalogs", cond)
            continue
        cats = jl(cpath)
        jac_map = {}
        for r in cats.itertuples(index=False):
            pos = r.target_position - 1
            tt = toks(r.entries[pos]["description"])
            js = [jac(tt, toks(e["description"])) for i, e in enumerate(r.entries) if i != pos]
            jac_map[r.content_hash] = (max(js), float(np.mean(js)))
        for renderer in ["claude", "dsh"]:
            p = os.path.join(root, f"results_{cond}_{renderer}.jsonl")
            if not os.path.exists(p):
                continue
            res = jl(p)
            res["correct"] = res.correct.astype(int)
            res = res.merge(tgt, on="content_hash")
            res["max_jac"] = res.content_hash.map(lambda h: jac_map.get(h, (np.nan, np.nan))[0])
            res["mean_jac"] = res.content_hash.map(lambda h: jac_map.get(h, (np.nan, np.nan))[1])
            k, n = int(res.correct.sum()), len(res)
            lo, hi = wilson(k, n)
            row = {"condition": cond, "renderer": renderer, "n": n,
                   "acc": round(100 * k / n, 1), "ci": f"[{lo:.1f}, {hi:.1f}]",
                   "max_jac": round(res.max_jac.mean(), 3), "mean_jac": round(res.mean_jac.mean(), 3),
                   "corr_max": round(float(np.corrcoef(res.max_jac.fillna(res.max_jac.mean()), res.correct)[0, 1]), 3),
                   "abstain": int((res.answer == "none").sum())}
            for q in ["S1_and_S2", "S1_only", "S2_only", "neither"]:
                g = res[res.quadrant == q]
                row[q] = round(100 * g.correct.mean(), 1)
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(R1, "table_all.csv"), index=False, encoding="utf-8-sig")
    print(t[["condition", "renderer", "n", "acc", "max_jac", "mean_jac", "corr_max"]].to_string(index=False))

    lines = ["# RQ2 总表（repo/domain + random/crowded × 两渲染，含 Jaccard）", "",
             "| 条件 | 渲染 | n | 准确率 | 95% CI | max_jac | mean_jac | r(max_jac,正确) | S1&S2 | S1_only | S2_only | neither |",
             "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in t.itertuples(index=False):
        lines.append(f"| {r.condition} | {r.renderer} | {r.n} | **{r.acc}%** | {r.ci} | {r.max_jac} | "
                     f"{r.mean_jac} | {r.corr_max} | {r.S1_and_S2} | {r.S1_only} | {r.S2_only} | {r.neither} |")
    open(os.path.join(R1, "table_all.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
