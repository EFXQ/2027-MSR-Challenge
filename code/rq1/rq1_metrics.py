#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""rq1_metrics.py — 按论文最终口径重算 H1 / H2 / H3（从 detect_metrics 的中间产物派生）

H1（发现与解析，统一口径）：
    front matter 不可解析；name 缺失 / 非 kebab / 长度不在 1–64 / ≠ 父目录名
H2（描述长度分布）：
    报告 description 的长度分布：缺失、1–500、501–1024、1025–1536、>1536；
    并给出 ≤500 / ≤1024 / ≤1536 的累计比例（Claude 1,536；DSH 500）
H3（字段白名单，分客户端）：
    H3_spec（Claude/规范，允许 6 个字段）与 H3_dsh（DSH，允许 6 个字段）

输入：detect_metrics.py dataset 模式产物 h_metrics_full.parquet
输出（--out 目录）：
    rq1_metrics.parquet   content_hash, h1, h2_bucket, h3_spec, h3_dsh, z1, z2, z2_strict, ...
    rq1_summary.json      全部计数/比例
    rq1_report.md         论文可用表

用法：
    python rq1_metrics.py --metrics out/h_metrics_full.parquet --out out
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import pandas as pd

H1_REASONS = ("invalid_front_matter", "name_missing", "name_invalid", "name_dir_mismatch")
DESC_BUCKETS = ["missing", "1-500", "501-1024", "1025-1536", ">1536"]


def pct(a, b):
    return round(100.0 * a / b, 2) if b else 0.0


def has(series, token):
    return series.fillna("").str.contains(token, regex=False)


def main():
    ap = argparse.ArgumentParser(description="按最终口径重算 H1/H2/H3")
    ap.add_argument("--metrics", required=True, help="h_metrics_full.parquet")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    m = pd.read_parquet(args.metrics, columns=[
        "content_hash", "name", "fm_ok", "h1_spec_reasons", "h1_dsh_reasons",
        "desc_len", "desc_norm_len", "h3_spec", "h3_dsh", "h3_spec_keys", "h3_dsh_keys",
        "z1", "z2", "z1_full", "z2_strict", "location_class"])
    n = len(m)

    # ---------- H1：front matter / name ----------
    r = m["h1_spec_reasons"].fillna("")
    h1_reason_parts = []
    for tok in H1_REASONS:
        hit = r.str.contains(tok, regex=False)
        h1_reason_parts.append(hit)
    h1 = pd.concat(h1_reason_parts, axis=1).any(axis=1).astype(int)
    m["h1"] = h1
    reasons = Counter()
    for tok in H1_REASONS:
        reasons[tok] = int(r.str.contains(tok, regex=False).sum())

    # ---------- H2：描述长度分布 ----------
    desc_len = m["desc_len"].fillna(0).astype(int)
    desc_norm = m["desc_norm_len"].fillna(0).astype(int)
    missing = (desc_len <= 0) | r.str.contains("description_missing|description_invalid", regex=True)
    bucket = pd.Series("missing", index=m.index)
    bucket[~missing & (desc_len <= 500)] = "1-500"
    bucket[~missing & (desc_len > 500) & (desc_len <= 1024)] = "501-1024"
    bucket[~missing & (desc_len > 1024) & (desc_len <= 1536)] = "1025-1536"
    bucket[~missing & (desc_len > 1536)] = ">1536"
    m["h2_bucket"] = bucket
    h2_counts = {b: int((bucket == b).sum()) for b in DESC_BUCKETS}
    nonmissing = n - h2_counts["missing"]
    h2 = {
        "buckets": h2_counts,
        "pct": {b: pct(h2_counts[b], n) for b in DESC_BUCKETS},
        "nonmissing": int(nonmissing),
        "le500": int((~missing & (desc_len <= 500)).sum()),
        "le1024": int((~missing & (desc_len <= 1024)).sum()),
        "le1536": int((~missing & (desc_len <= 1536)).sum()),
        "le500_pct": pct(int((~missing & (desc_len <= 500)).sum()), nonmissing),
        "le1024_pct": pct(int((~missing & (desc_len <= 1024)).sum()), nonmissing),
        "le1536_pct": pct(int((~missing & (desc_len <= 1536)).sum()), nonmissing),
        "dsh_le500_pct": pct(int((~missing & (desc_norm <= 500)).sum()), nonmissing),
        "median_len": int(desc_len[~missing].median()) if nonmissing else 0,
    }

    # ---------- H3：字段白名单（分客户端） ----------
    def h3_stat(col, keys_col):
        valid = m[col] >= 0
        k = int((m[col] == 1).sum())
        keys = Counter()
        for s in m.loc[m[col] == 1, keys_col].fillna(""):
            for x in str(s).split(","):
                if x.strip():
                    keys[x.strip()] += 1
        return {"n": int(valid.sum()), "count": k, "pct": pct(k, int(valid.sum())),
                "top_keys": dict(keys.most_common(15))}

    h3_spec = h3_stat("h3_spec", "h3_spec_keys")
    h3_dsh = h3_stat("h3_dsh", "h3_dsh_keys")

    # ---------- 加载指示 ----------
    z1 = int(m["z1_full"].sum())            # DSH：name+desc+调用开关+无废弃键
    z2 = int(((m["h1"] == 0) & (desc_len >= 1) & (desc_len <= 1024) & (m["h3_spec"] == 0)).sum())
    z2_strict = int(((m["h1"] == 0) & (desc_len >= 1) & (desc_len <= 1024)
                     & (m["h3_spec"] == 0) & (m["z1_full"] == 1)).sum())
    three_way = z2_strict

    out = m[["content_hash", "h1", "h2_bucket", "h3_spec", "h3_dsh", "z1_full"]].copy()
    out["desc_len"] = desc_len.values
    out["desc_missing"] = missing.astype(int).values
    out["z1"] = m["z1_full"].astype(int)
    out["z2"] = ((m["h1"] == 0) & (desc_len >= 1) & (desc_len <= 1024) & (m["h3_spec"] == 0)).astype(int)
    out["z2_strict"] = ((out.z2 == 1) & (m["z1_full"] == 1)).astype(int)
    out.to_parquet(os.path.join(args.out, "rq1_metrics.parquet"), index=False)

    summary = {
        "n": int(n),
        "H1": {"count": int(h1.sum()), "pct": pct(int(h1.sum()), n), "reasons": dict(reasons)},
        "H2": h2,
        "H3_spec": h3_spec,
        "H3_dsh": h3_dsh,
        "z1": z1, "z1_pct": pct(z1, n),
        "z2": z2, "z2_pct": pct(z2, n),
        "z2_strict": z2_strict, "z2_strict_pct": pct(z2_strict, n),
        "three_way": three_way, "three_way_pct": pct(three_way, n),
    }
    with open(os.path.join(args.out, "rq1_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:2500])

    lines = [
        "# RQ1 硬指标（最终口径）", "",
        f"样本：{n:,} 条去重 skill 内容", "",
        "## H1 发现与解析", "",
        f"- 不合规：**{int(h1.sum()):,}（{pct(int(h1.sum()), n)}%）**",
        "", "| 原因 | n |", "|---|---:|",
    ]
    for k, v in reasons.items():
        lines.append(f"| {k} | {v:,} |")
    lines += ["", "## H2 描述长度分布", "",
              "| 长度区间 | n | 占全体 |", "|---|---:|---:|"]
    for b in DESC_BUCKETS:
        lines.append(f"| {b} | {h2_counts[b]:,} | {pct(h2_counts[b], n)}% |")
    lines += ["", f"- ≤500：{h2['le500']:,}（非缺失中 {h2['le500_pct']}%）",
              f"- ≤1024：{h2['le1024']:,}（非缺失中 {h2['le1024_pct']}%）",
              f"- ≤1536：{h2['le1536']:,}（非缺失中 {h2['le1536_pct']}%）",
              f"- DSH 归一化后 ≤500：{h2['dsh_le500_pct']}%",
              "", "## H3 字段白名单", "",
              f"- Claude/规范：{h3_spec['count']:,}（{h3_spec['pct']}%，分母 {h3_spec['n']:,}）",
              f"- DSH：{h3_dsh['count']:,}（{h3_dsh['pct']}%，分母 {h3_dsh['n']:,}）", "",
              "## 加载与三方合规", "",
              f"- z1（DSH 可加载）：{z1:,}（{pct(z1, n)}%）",
              f"- z2（规范/Claude 上传）：{z2:,}（{pct(z2, n)}%）",
              f"- **三方合规：{three_way:,}（{pct(three_way, n)}%）**", ""]
    with open(os.path.join(args.out, "rq1_report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    main()
