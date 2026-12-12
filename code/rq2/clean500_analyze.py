"""clean500 分析：准确率、S1/S2 差值、Jaccard、唯一子集。"""
from __future__ import annotations

import json
import math
import os
import re

import numpy as np
import pandas as pd

W = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
RUN = os.path.join(W, "clean500_run")
CONDS = ["repo", "random10", "crowded10", "random200", "crowded200"]
TOK = re.compile(r"[a-z0-9]{3,}")
try:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as STOP
except Exception:  # noqa: BLE001
    STOP = set()


def jl(p):
    return pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8") if l.strip()])


def toks(s):
    return {t for t in TOK.findall((s or "").lower()) if t not in STOP}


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


def newcombe(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1 / 100) ** 2 + (u2 / 100 - p2) ** 2)
    hi = d + math.sqrt((u1 / 100 - p1) ** 2 + (p2 - l2 / 100) ** 2)
    return 100 * lo, 100 * hi


def main():
    tgt = pd.read_csv(os.path.join(RUN, "targets.csv"))[["content_hash", "quadrant"]]
    rows, qrows, jrows = [], [], []
    jac_store = []
    for cond in CONDS:
        res = jl(os.path.join(RUN, f"results_{cond}.jsonl"))
        res["correct"] = res.correct.astype(int)
        cats = {r["content_hash"]: r for r in
                (json.loads(l) for l in open(os.path.join(RUN, f"catalogs_{cond}.jsonl"), encoding="utf-8") if l.strip())}
        judge = jl(os.path.join(RUN, f"judge_{cond}.jsonl"))
        d = res.merge(tgt, on="content_hash").merge(judge[["content_hash", "unique"]], on="content_hash", how="left")
        k, n = int(d.correct.sum()), len(d)
        lo, hi = wilson(k, n)
        u = d[d.unique == 1]
        rows.append({"condition": cond, "n": n, "acc": round(100 * k / n, 1), "ci": f"[{lo:.1f}, {hi:.1f}]",
                     "abstain": int((d.answer == "none").sum()),
                     "unique": int((d.unique == 1).sum()), "unique_pct": round(100 * (d.unique == 1).mean(), 1),
                     "acc_unique": round(100 * u.correct.mean(), 1) if len(u) else None})
        for q in ["S1_and_S2", "S1_only", "S2_only", "neither"]:
            g = d[d.quadrant == q]
            qrows.append({"condition": cond, "quadrant": q, "n": len(g), "acc": round(100 * g.correct.mean(), 1)})
        b = d[d.quadrant == "S1_and_S2"]
        nn = d[d.quadrant == "neither"]
        lo2, hi2 = newcombe(b.correct.sum(), len(b), nn.correct.sum(), len(nn))
        qrows.append({"condition": cond, "quadrant": "delta_both_minus_neither", "n": len(b) + len(nn),
                      "acc": round(100 * (b.correct.mean() - nn.correct.mean()), 1),
                      "ci": f"[{lo2:+.1f}, {hi2:+.1f}]"})

        for h, c in cats.items():
            target = c["entries"][c["target_position"] - 1]
            others = [e for i, e in enumerate(c["entries"]) if i != c["target_position"] - 1]
            tt = toks(target["description"])
            js = [jac(tt, toks(e["description"])) for e in others]
            jac_store.append({"condition": cond, "content_hash": h,
                              "max_jac": max(js), "mean_jac": float(np.mean(js))})
    jacd = pd.DataFrame(jac_store)
    for cond in CONDS:
        g = jacd[jacd.condition == cond]
        jrows.append({"condition": cond, "n": len(g), "max_jac_mean": round(g.max_jac.mean(), 3),
                      "max_jac_median": round(g.max_jac.median(), 3),
                      "mean_jac_mean": round(g.mean_jac.mean(), 3)})

    # Jaccard 分层：把每个条件的 target 按 max_jac 四分位，看准确率
    print("## 条件准确率")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n## 四象限 + 差值")
    print(pd.DataFrame(qrows).to_string(index=False))
    print("\n## Jaccard")
    print(pd.DataFrame(jrows).to_string(index=False))

    print("\n## 按 max_jac 四分位的准确率")
    for cond in CONDS:
        res = jl(os.path.join(RUN, f"results_{cond}.jsonl"))
        res["correct"] = res.correct.astype(int)
        g = res.merge(jacd[jacd.condition == cond], on="content_hash")
        g["q"] = pd.qcut(g.max_jac.rank(method="first"), 4, labels=["Q1低", "Q2", "Q3", "Q4高"])
        tab = g.groupby("q", observed=True).correct.agg(["mean", "size"])
        print(cond, {str(i): (round(100 * r["mean"], 1), int(r["size"])) for i, r in tab.iterrows()})

    out = {"conditions": rows, "quadrants": qrows, "jaccard": jrows}
    json.dump(out, open(os.path.join(RUN, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    lines = ["# clean500 结果（全部 description ≤500，DSH 无截断）", "",
             "## 条件准确率", "", "| 条件 | n | 准确率 | 95% CI | 弃选 | 唯一率 | 唯一子集准确率 |",
             "|---|---:|---:|---|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['condition']} | {r['n']} | **{r['acc']}%** | {r['ci']} | {r['abstain']} | "
                     f"{r['unique_pct']}% | {r['acc_unique']}% |")
    lines += ["", "## 四象限与 S1&S2 差值", "", "| 条件 | 象限 | n | 准确率 |", "|---|---|---:|---:|"]
    for r in qrows:
        if r["quadrant"] == "delta_both_minus_neither":
            lines.append(f"| {r['condition']} | **Δ(S1&S2 − neither)** | {r['n']} | **{r['acc']}pp** {r.get('ci','')} |")
        else:
            lines.append(f"| {r['condition']} | {r['quadrant']} | {r['n']} | {r['acc']}% |")
    lines += ["", "## Jaccard", "", "| 条件 | max_jac 均值 | max_jac 中位 | mean_jac 均值 |",
              "|---|---:|---:|---:|"]
    for r in jrows:
        lines.append(f"| {r['condition']} | {r['max_jac_mean']} | {r['max_jac_median']} | {r['mean_jac_mean']} |")
    open(os.path.join(RUN, "report.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
