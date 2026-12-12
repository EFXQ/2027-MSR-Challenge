"""对比：设计 query（要求唯一） vs 中性 query；并做长度匹配的 S2 检验。"""
from __future__ import annotations

import glob
import json
import math
import os
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.families import Binomial

W = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
N = os.path.join(W, "neutral_run")
R1 = os.path.join(W, "rq2_final")


def jl(p):
    return pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8") if l.strip()])


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def dlens():
    pool = pd.read_parquet(os.path.join(W, "task6_inputs", "candidate_pool.parquet"),
                           columns=["content_hash", "description"])
    ws = re.compile(r"\s+")
    return {h: len(ws.sub(" ", str(d)).strip().encode("utf-16-le")) // 2
            for h, d in zip(pool.content_hash, pool.description)}


def main():
    tgt = pd.read_csv(os.path.join(W, "task5_run", "targets_600.csv"))[["content_hash", "quadrant"]]
    dl = dlens()
    tgt["dlen"] = tgt.content_hash.map(dl)
    tgt["lenbin"] = pd.cut(tgt.dlen, [0, 250, 500, 10000], labels=["<250", "250-500", ">500"])

    # ---------- A. 设计 query vs 中性 query（同 target、同目录）----------
    rows = []
    for cond in ["repo", "crowded10"]:
        orig = jl(os.path.join(R1, f"results_{cond}_claude.jsonl"))
        neu = jl(os.path.join(N, f"results_{cond}.jsonl"))
        nj = jl(os.path.join(N, f"judge_{cond}.jsonl"))
        for label, d in [("designed", orig), ("neutral", neu)]:
            d = d.copy(); d["correct"] = d.correct.astype(int)
            d = d.merge(tgt, on="content_hash")
            d = d[d.content_hash.isin(neu.content_hash)]
            k, n = int(d.correct.sum()), len(d)
            lo, hi = wilson(k, n)
            s2 = d[d.quadrant == "S2_only"]; ne = d[d.quadrant == "neither"]
            rows.append({"cond": cond, "qset": label, "n": n, "acc": round(100 * k / n, 1),
                         "ci": f"[{lo:.1f}, {hi:.1f}]", "S2_only": round(100 * s2.correct.mean(), 1),
                         "neither": round(100 * ne.correct.mean(), 1),
                         "S2_neither_delta": round(100 * (s2.correct.mean() - ne.correct.mean()), 1),
                         "n_S2": len(s2), "n_ne": len(ne)})
        rows[-1]["unique_pct"] = round(100 * (nj.unique == 1).mean(), 1)
    # 补 designed 的 unique（来自旧的 judge 不存在，标 NA）
    a = pd.DataFrame(rows)
    print("== A. 设计 vs 中性 query ==")
    print(a.to_string(index=False))

    # ---------- B. 长度匹配：250-500 区间内 S2 vs neither（设计 query，多条件）----------
    print("\n== B. 250-500 字符内 S2_only vs neither（设计 query）==")
    rows = []
    for p in sorted(glob.glob(os.path.join(R1, "results_*_claude.jsonl"))):
        cond = os.path.basename(p)[len("results_"):-len("_claude.jsonl")]
        d = jl(p); d["correct"] = d.correct.astype(int); d = d.merge(tgt, on="content_hash")
        g = d[d.lenbin == "250-500"]
        s2 = g[g.quadrant == "S2_only"]; ne = g[g.quadrant == "neither"]
        if len(s2) < 10 or len(ne) < 10:
            continue
        rows.append({"cond": cond, "n_S2": len(s2), "n_ne": len(ne),
                     "S2": round(100 * s2.correct.mean(), 1), "neither": round(100 * ne.correct.mean(), 1),
                     "delta": round(100 * (s2.correct.mean() - ne.correct.mean()), 1)})
    print(pd.DataFrame(rows).to_string(index=False))

    # ---------- C. GEE（中性 query，控制长度）----------
    rows = []
    for cond in ["repo", "crowded10"]:
        d = jl(os.path.join(N, f"results_{cond}.jsonl")); d["correct"] = d.correct.astype(int)
        d["cond"] = cond; rows.append(d[["content_hash", "correct", "cond"]])
    d = pd.concat(rows, ignore_index=True).merge(tgt, on="content_hash")
    d["S1"] = d.quadrant.isin(["S1_and_S2", "S1_only"]).astype(int)
    d["S2"] = d.quadrant.isin(["S1_and_S2", "S2_only"]).astype(int)
    d["logdlen"] = np.log(d.dlen.clip(lower=20))
    m = sm.GEE.from_formula("correct ~ S1 + S2 + logdlen + C(cond)", groups="content_hash",
                            data=d, family=Binomial()).fit()
    print("\n== C. 中性 query GEE（控制长度）==")
    print(pd.DataFrame({"coef": m.params, "p": m.pvalues}).round(3).to_string())

    # 设计 query 的同子集 GEE 作对照
    rows = []
    for cond in ["repo", "crowded10"]:
        d = jl(os.path.join(R1, f"results_{cond}_claude.jsonl")); d["correct"] = d.correct.astype(int)
        d["cond"] = cond; rows.append(d[["content_hash", "correct", "cond"]])
    d2 = pd.concat(rows, ignore_index=True).merge(tgt, on="content_hash")
    d2 = d2[d2.content_hash.isin(d.content_hash)]
    d2["S1"] = d2.quadrant.isin(["S1_and_S2", "S1_only"]).astype(int)
    d2["S2"] = d2.quadrant.isin(["S1_and_S2", "S2_only"]).astype(int)
    d2["logdlen"] = np.log(d2.dlen.clip(lower=20))
    m2 = sm.GEE.from_formula("correct ~ S1 + S2 + logdlen + C(cond)", groups="content_hash",
                             data=d2, family=Binomial()).fit()
    print("\n== D. 设计 query 同子集 GEE（对照）==")
    print(pd.DataFrame({"coef": m2.params, "p": m2.pvalues}).round(3).to_string())


if __name__ == "__main__":
    main()
