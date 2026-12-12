#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""three_way_subset.py — 三方合规子集 + S1/S2 象限（RQ1 的核心数字）

最终口径（与 rq1_metrics.py 一致）：
    H1   = front matter 不可解析 / name 缺失 / 非 kebab / 长度不在 1–64 / ≠ 父目录名
    H2   = description 长度分布（≤500 / ≤1024 / ≤1536；报告用，不参与合规判定）
    H3   = 字段白名单（分 Claude/规范 与 DSH 两套）
    DSH  = z1（name+desc 非空 + 调用开关合法 + 无废弃驼峰键）
    Claude 上传 = 规范：H1 合规 + description 1–1024 + H3_spec 合规

    三方合规 = H1 == 0 & 1 ≤ len(description) ≤ 1024 & H3_spec == 0 & z1 == 1
             （实测规范合规 ⇒ DSH 可加载，0 例外）

输入：
  --metrics  rq1_metrics.parquet（rq1_metrics.py 的输出）
  --base     skill_base 描述表：content_hash, name, description
  --labels   s12_labels.parquet（s12_rules.py 的输出）
输出（--out 目录）：
  three_way_subset.parquet、three_way_summary.json、three_way_table.md

用法：
  python three_way_subset.py --metrics out/rq1_metrics.parquet \
      --base skill_base_v5.parquet --labels out/s12_labels.parquet --out out
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd


def pct(a, b):
    return round(100.0 * a / b, 2) if b else 0.0


def main():
    ap = argparse.ArgumentParser(description="三方合规子集与 S1/S2 象限")
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    m = pd.read_parquet(args.metrics, columns=[
        "content_hash", "h1", "h2_bucket", "h3_spec", "h3_dsh", "z1", "z2", "desc_len"])
    base = pd.read_parquet(args.base, columns=["content_hash", "name", "description"])
    lab = pd.read_parquet(args.labels, columns=["content_hash", "S1_rule", "S2_rule"])

    d = m.merge(base, on="content_hash", how="inner").merge(lab, on="content_hash", how="left")
    d = d.drop_duplicates("content_hash")
    n_all = len(d)

    compliant = (d.h1 == 0) & (d.desc_len >= 1) & (d.desc_len <= 1024) & (d.h3_spec == 0) & (d.z1 == 1)
    sub = d[compliant].copy()
    sub["S1"] = sub["S1_rule"].fillna(0).astype(int)
    sub["S2"] = sub["S2_rule"].fillna(0).astype(int)
    sub["quadrant"] = "neither"
    sub.loc[(sub.S1 == 1) & (sub.S2 == 0), "quadrant"] = "S1_only"
    sub.loc[(sub.S1 == 0) & (sub.S2 == 1), "quadrant"] = "S2_only"
    sub.loc[(sub.S1 == 1) & (sub.S2 == 1), "quadrant"] = "S1_and_S2"
    sub.to_parquet(os.path.join(args.out, "three_way_subset.parquet"), index=False)

    n = len(sub)
    summary = {
        "n_all": int(n_all),
        "n_three_way": int(n),
        "three_way_pct": pct(n, n_all),
        "quadrants": {k: int(v) for k, v in sub.quadrant.value_counts().items()},
        "S1_pct": pct(int(sub.S1.sum()), n),
        "S2_pct": pct(int(sub.S2.sum()), n),
    }
    with open(os.path.join(args.out, "three_way_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=1))

    q = summary["quadrants"]
    lines = ["# 三方合规子集（RQ1）", "",
             f"- 参与检测（去重内容）：{n_all:,}",
             f"- **三方合规**：{n:,}（**{summary['three_way_pct']}%**）",
             f"- S1（何时用）覆盖：{summary['S1_pct']}%｜S2（何时不用）覆盖：{summary['S2_pct']}%", "",
             "| 象限 | n | 占子集 |", "|---|---:|---:|"]
    for k in ["S1_and_S2", "S1_only", "S2_only", "neither"]:
        lines.append(f"| {k} | {q.get(k, 0):,} | {pct(q.get(k, 0), n)}% |")
    with open(os.path.join(args.out, "three_way_table.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
