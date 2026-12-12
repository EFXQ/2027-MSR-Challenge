"""按审阅意见重算：漏斗、S1/S2 同分母、acceptable-set、McNemar。"""
from __future__ import annotations

import json
import math
import os
import re

import pandas as pd

W = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
C = os.path.join(W, "clean500_run")
NAME_TOKENS = ["invalid_front_matter", "name_missing", "name_invalid", "name_dir_mismatch"]


def jl(p):
    return pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8") if l.strip()])


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def main():
    h = pd.read_parquet(os.path.join(W, "h_metrics_full.parquet"),
                        columns=["content_hash", "fm_ok", "h1_spec_reasons", "desc_len", "h3_spec", "z1_full"])
    n = len(h)
    reasons = h.h1_spec_reasons.fillna("")

    def has_name_debt(s):
        return any(t in str(s) for t in NAME_TOKENS)
    h1_name = reasons.map(has_name_debt)
    fm = h.fm_ok == 1
    name_ok = fm & ~h1_name
    desc_ok = name_ok & (h.desc_len >= 1) & (h.desc_len <= 1024)
    fields_ok = desc_ok & (h.h3_spec == 0)
    z1_ok = fields_ok & (h.z1_full == 1)
    steps = [n, int(fm.sum()), int(name_ok.sum()), int(desc_ok.sum()), int(fields_ok.sum()), int(z1_ok.sum())]
    labels = ["全量", "front matter 可解析", "H1（name）合规", "description 1–1,024", "H3_spec 合规", "z1 可加载（=三方合规）"]
    print("funnel:")
    for lab, s in zip(labels, steps):
        print(f"  {lab}: {s:,} ({100*s/n:.2f}%)")
    print("drops:", [steps[i] - steps[i + 1] for i in range(len(steps) - 1)])

    # H1 首个失败原因（互斥，仅 name/parse）
    h1 = h[h1_name].copy()
    def first(s):
        for tok in NAME_TOKENS:
            if tok in str(s):
                return tok
        return "other"
    h1["first"] = h1.h1_spec_reasons.map(first)
    print("H1 exclusive:", h1["first"].value_counts().to_dict(), "total", len(h1))

    # S1/S2 与 front matter 非缺失同分母
    lab = pd.read_parquet(os.path.join(W, "rq1", "s12_full_labels.parquet"))
    d = h[["content_hash", "desc_len"]].merge(lab, on="content_hash")
    d = d[d.desc_len > 0]
    print("S1/S2 frontmatter-nonmissing:", len(d),
          int(d.S1_rule.sum()), round(100 * d.S1_rule.mean(), 2),
          int(d.S2_rule.sum()), round(100 * d.S2_rule.mean(), 2))

    # acceptable-set accuracy（clean500）
    kebab = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
    rows = []
    for cond in ["repo", "random10", "crowded10", "random200", "crowded200"]:
        res = jl(os.path.join(C, f"results_{cond}.jsonl"))
        jud = jl(os.path.join(C, f"judge_{cond}.jsonl"))
        res["correct"] = res.correct.astype(int)
        res["answer"] = res.answer.fillna("").str.casefold()
        d = res.merge(jud[["content_hash", "unique", "judge_raw"]], on="content_hash")
        def accept(row):
            names = {nm for nm in kebab.findall(str(row.judge_raw or "").lower()) if "-" in nm}
            names.add(str(row.target_name).casefold())
            return names
        d["accept"] = d.apply(accept, axis=1)
        d["correct_any"] = [int(a in s or c == 1) for a, s, c in zip(d.answer, d.accept, d.correct)]
        rows.append({"cond": cond, "n": len(d), "single": round(100 * d.correct.mean(), 1),
                     "accept_set": round(100 * d.correct_any.mean(), 1)})
    print("\nacceptable-set:")
    print(pd.DataFrame(rows).to_string(index=False))

    # McNemar：crowded200/random200 S1&S2 长/短描述
    t = pd.read_csv(os.path.join(W, "task5_run", "targets_600.csv"))[["content_hash", "quadrant"]]
    pool = pd.read_parquet(os.path.join(W, "task6_inputs", "candidate_pool.parquet"),
                           columns=["content_hash", "description"])
    ws = re.compile(r"\s+")
    dl = {h_: len(ws.sub(" ", str(s)).strip().encode("utf-16-le")) // 2 for h_, s in zip(pool.content_hash, pool.description)}
    R6 = r"D:\System\File\deepseek-harness\default-workspace\received\任务6\任务6_实验输出"
    cl = jl(os.path.join(R6, "results_claude.jsonl")); ds = jl(os.path.join(R6, "results_dsh.jsonl"))
    for x in (cl, ds):
        x["correct"] = x.correct.astype(int)
    p = cl[cl["size"] == 200][["content_hash", "comp", "correct"]].merge(
        ds[ds["size"] == 200][["content_hash", "comp", "correct"]], on=["content_hash", "comp"], suffixes=("_c", "_d"))
    p = p.merge(t, on="content_hash"); p["dlen"] = p.content_hash.map(dl)
    print("\nMcNemar:")
    for comp in ["crowded", "random"]:
        for grp, sub in [("long>500", p[(p.comp == comp) & (p.quadrant == "S1_and_S2") & (p.dlen > 500)]),
                         ("short<=500", p[(p.comp == comp) & (p.quadrant == "S1_and_S2") & (p.dlen <= 500)])]:
            b = int(((sub.correct_c == 1) & (sub.correct_d == 0)).sum())
            c = int(((sub.correct_c == 0) & (sub.correct_d == 1)).sum())
            print(f"  {comp} {grp} n={len(sub)} claude={100*sub.correct_c.mean():.1f} dsh={100*sub.correct_d.mean():.1f} "
                  f"b/c={b}/{c} p={mcnemar(b,c):.3f}")


if __name__ == "__main__":
    main()
