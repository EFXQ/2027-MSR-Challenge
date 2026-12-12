# -*- coding: utf-8 -*-
"""选债务严重度测试集：D = H1 + H2(>1024) + H3 + S1缺失 + S2缺失，每个分数段 50 个（D5 不足则全取）。"""
import os
import pandas as pd

W = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
OUT = os.path.join(W, "debt_run")
os.makedirs(OUT, exist_ok=True)
TOK = ["invalid_front_matter", "name_missing", "name_invalid", "name_dir_mismatch"]
SEED = 20261207

h = pd.read_parquet(os.path.join(W, "h_metrics_full.parquet"))
lab = pd.read_parquet(os.path.join(W, "rq1", "s12_full_labels.parquet"))
d = h.merge(lab[["content_hash", "S1_rule", "S2_rule"]], on="content_hash", how="left")
r = d.h1_spec_reasons.fillna("")
d["H1"] = r.map(lambda s: int(any(t in str(s) for t in TOK)))
d["H2"] = (d.desc_len > 1024).astype(int)
d["H3"] = d.h3_spec.astype(int)
d["S1m"] = (1 - d.S1_rule.fillna(0)).astype(int)
d["S2m"] = (1 - d.S2_rule.fillna(0)).astype(int)
d["D"] = d[["H1", "H2", "H3", "S1m", "S2m"]].sum(axis=1)

rout = (d.desc_len > 0) & d.name.fillna("").str.len().gt(0) & (d.is_english == 1)
d = d[rout].copy()
print("routable English", len(d), d.D.value_counts().sort_index().to_dict())

picks = []
for score in [1, 2, 3, 4, 5]:
    g = d[d.D == score]
    n = min(50, len(g))
    picks.append(g.sample(n=n, random_state=SEED + score))
out = pd.concat(picks, ignore_index=True)
out = out[["content_hash", "name", "D", "H1", "H2", "H3", "S1m", "S2m", "desc_len", "is_english"]]
out.to_csv(os.path.join(OUT, "targets.csv"), index=False, encoding="utf-8-sig")
print("picked", len(out), out.D.value_counts().sort_index().to_dict())
