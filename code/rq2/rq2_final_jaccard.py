"""给 rq2_final 总表加 Jaccard（max/mean）与相似度-准确率相关。"""
from __future__ import annotations

import json
import math
import os
import re

import numpy as np
import pandas as pd

W = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
RUN = os.path.join(W, "rq2_final")
CONDS = ["repo", "domain", "random10", "crowded10"]
REND = ["claude", "dsh"]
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
    jac_stats = {}
    for cond in CONDS:
        rows = jl(os.path.join(RUN, f"catalogs_{cond}.jsonl"))
        recs = []
        for r in rows.itertuples(index=False):
            entries = r.entries
            pos = r.target_position - 1
            target = entries[pos]
            tt = toks(target["description"])
            js = [jac(tt, toks(e["description"])) for i, e in enumerate(entries) if i != pos]
            recs.append({"content_hash": r.content_hash, "max_jac": max(js), "mean_jac": float(np.mean(js)),
                         "n_candidates": len(entries)})
        d = pd.DataFrame(recs)
        jac_stats[cond] = d
        print(cond, "n", len(d), "max", round(d.max_jac.mean(), 3), "mean", round(d.mean_jac.mean(), 3))

    out = []
    for cond in CONDS:
        for r in REND:
            p = os.path.join(RUN, f"results_{cond}_{r}.jsonl")
            if not os.path.exists(p):
                continue
            res = jl(p)
            res["correct"] = res.correct.astype(int)
            res = res.merge(tgt, on="content_hash").merge(jac_stats[cond], on="content_hash")
            k, n = int(res.correct.sum()), len(res)
            lo, hi = wilson(k, n)
            row = {"condition": cond, "renderer": r, "n": n, "acc": round(100 * k / n, 1),
                   "ci": f"[{lo:.1f}, {hi:.1f}]", "abstain": int((res.answer == "none").sum()),
                   "max_jac": round(res.max_jac.mean(), 3), "mean_jac": round(res.mean_jac.mean(), 3),
                   "corr_max_correct": round(float(np.corrcoef(res.max_jac, res.correct)[0, 1]), 3),
                   "corr_mean_correct": round(float(np.corrcoef(res.mean_jac, res.correct)[0, 1]), 3)}
            for q in ["S1_and_S2", "S1_only", "S2_only", "neither"]:
                g = res[res.quadrant == q]
                row[q] = round(100 * g.correct.mean(), 1)
            out.append(row)
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(RUN, "summary.csv"), index=False, encoding="utf-8-sig")
    print(t[["condition", "renderer", "n", "acc", "max_jac", "mean_jac", "corr_max_correct", "corr_mean_correct"]].to_string(index=False))

    lines = ["# RQ2：四条件 × 两渲染 × 四象限（含 Jaccard）", "",
             "| 条件 | 渲染 | n | 准确率 | 95% CI | max_jac | mean_jac | r(max_jac, 正确) | S1&S2 | S1_only | S2_only | neither |",
             "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in t.itertuples(index=False):
        lines.append(f"| {r.condition} | {r.renderer} | {r.n} | **{r.acc}%** | {r.ci} | {r.max_jac} | "
                     f"{r.mean_jac} | {r.corr_max_correct} | {r.S1_and_S2} | {r.S1_only} | {r.S2_only} | {r.neither} |")
    open(os.path.join(RUN, "report.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
