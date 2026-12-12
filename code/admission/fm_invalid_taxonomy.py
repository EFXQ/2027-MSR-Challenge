# -*- coding: utf-8 -*-
"""抽样归类 front matter 不可解析的原因。"""
import glob
import json
import os
import random
import re

import pandas as pd
import yaml

W = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
ART = r"D:\datasets\gitskills\data\artifacts"
N = 2000
SEED = 20261207
OPEN = re.compile(r"^---[ \t]*\r?\n")
CLOSE = re.compile(r"^---[ \t]*$", re.M)


def classify(text):
    if not isinstance(text, str) or not text:
        return "empty_content", ""
    t = text
    if t.startswith("\ufeff"):
        return "bom_prefix", t[:80]
    if t.startswith("\n") or t.startswith(" ") or t.startswith("\t"):
        return "leading_whitespace", t[:80]
    if not t.startswith("---"):
        first = t.splitlines()[0] if t.splitlines() else ""
        return "no_frontmatter", first[:80]
    # first line must be exactly ---
    first = t.splitlines()[0]
    if first.strip() != "---":
        return "opening_line_not_exact", first[:80]
    m = OPEN.match(t)
    if not m:
        return "opening_line_not_exact", first[:80]
    rest = t[m.end():]
    cm = CLOSE.search(rest)
    if not cm:
        return "no_closing_delimiter", rest[:120]
    fm = rest[:cm.start()]
    if not fm.strip():
        return "empty_frontmatter", ""
    try:
        y = yaml.safe_load(fm)
    except Exception as e:  # noqa: BLE001
        msg = str(e).splitlines()[0][:80]
        return "yaml_error", msg
    if not isinstance(y, dict):
        return f"not_mapping:{type(y).__name__}", str(y)[:80]
    return "parsed_ok_but_flagged", fm[:80]


def main():
    h = pd.read_parquet(os.path.join(W, "h_metrics_full.parquet"),
                        columns=["content_hash", "h1_spec_reasons"])
    bad = h[h.h1_spec_reasons.fillna("").str.contains("invalid_front_matter")]
    print("invalid_front_matter", len(bad))
    rng = random.Random(SEED)
    sample = rng.sample(bad.content_hash.tolist(), min(N, len(bad)))
    want = set(sample)
    rows = {}
    for p in sorted(glob.glob(os.path.join(ART, "*.parquet"))):
        df = pd.read_parquet(p, columns=["file_sha", "content"],
                             filters=[("file_sha", "in", sorted(want))])
        for h_, c in zip(df.file_sha.tolist(), df.content.tolist()):
            rows.setdefault(h_, c)
    out = []
    for h_ in sample:
        cat, detail = classify(rows.get(h_, ""))
        out.append({"content_hash": h_, "category": cat, "detail": detail})
    d = pd.DataFrame(out)
    print(d.category.value_counts().to_string())
    print("\nexamples:")
    for cat, g in d.groupby("category"):
        ex = g.head(2)
        for r in ex.itertuples(index=False):
            print(cat, "|", r.detail[:120].replace("\n", "\\n"))
    d.to_csv(os.path.join(W, "fm_invalid_sample.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
