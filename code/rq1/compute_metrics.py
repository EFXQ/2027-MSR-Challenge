#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""compute_metrics.py — RQ1 一键计算全部指标（H1 / H2 / H3 / z1 / z2 / S1 / S2 / 三方合规）

依次调用同目录的 4 个脚本，最后汇总成一份报告：
  1) detect_metrics.py  → h_metrics_full.parquet（原始解析与逐条指标）
  2) rq1_metrics.py     → 最终口径的 H1 / H2 / H3 / z（rq1_metrics.parquet + summary）
  3) s12_rules.py       → S1 / S2 规则标签
  4) three_way_subset.py→ 三方合规子集 + 四象限

用法（全量）：
  python compute_metrics.py --artifacts "D:\datasets\gitskills\data\artifacts" \
      --base rq1/skill_base_v5.parquet --out out --jobs 8

用法（基于已有检测结果，跳过第 1 步）：
  python compute_metrics.py --base rq1/skill_base_v5.parquet --out out \
      --reuse-metrics out/h_metrics_full.parquet

输出：
  out/metrics_report.md    全部指标一张报告（可直接改论文表）
  out/metrics_summary.json 机器可读
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def load(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def main():
    ap = argparse.ArgumentParser(description="RQ1 全部指标一键计算")
    ap.add_argument("--artifacts", default="", help="GitSkills artifacts 目录（*.parquet）")
    ap.add_argument("--base", required=True, help="skill_base 描述表 parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--reuse-metrics", default="", help="已有 h_metrics_full.parquet 时跳过扫描")
    ap.add_argument("--no-excel", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    metrics = os.path.join(args.out, "h_metrics_full.parquet")
    if args.reuse_metrics:
        metrics = args.reuse_metrics
    else:
        if not args.artifacts:
            raise SystemExit("需要 --artifacts 或 --reuse-metrics")
        cmd = [sys.executable, os.path.join(HERE, "detect_metrics.py"), "dataset",
               "--artifacts", args.artifacts, "--base", args.base, "--out", args.out,
               "--jobs", str(args.jobs)]
        if args.no_excel:
            cmd.append("--no-excel")
        run(cmd)

    run([sys.executable, os.path.join(HERE, "rq1_metrics.py"),
         "--metrics", metrics, "--out", args.out])
    run([sys.executable, os.path.join(HERE, "s12_rules.py"),
         "--base", args.base, "--out", args.out])
    run([sys.executable, os.path.join(HERE, "three_way_subset.py"),
         "--metrics", os.path.join(args.out, "rq1_metrics.parquet"),
         "--base", args.base,
         "--labels", os.path.join(args.out, "s12_labels.parquet"),
         "--out", args.out])

    r = load(os.path.join(args.out, "rq1_summary.json"))
    s = load(os.path.join(args.out, "s12_summary.json"))
    t = load(os.path.join(args.out, "three_way_summary.json"))
    summary = {"rq1": r, "s12": s, "three_way": t}
    with open(os.path.join(args.out, "metrics_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    h2 = r["H2"]
    lines = [
        "# Skill 接口债指标（RQ1）", "",
        f"样本：{r['n']:,} 条去重 skill 内容（dedup_primary=1）", "",
        "## H1 发现与解析", "",
        f"**不合规 {r['H1']['count']:,}（{r['H1']['pct']}%）**", "",
        "| 原因 | n |", "|---|---:|",
    ]
    for k, v in r["H1"]["reasons"].items():
        lines.append(f"| {k} | {v:,} |")
    lines += ["", "## H2 描述长度分布", "",
              "| 区间 | n | 占全体 |", "|---|---:|---:|"]
    for b in ["missing", "1-500", "501-1024", "1025-1536", ">1536"]:
        lines.append(f"| {b} | {h2['buckets'][b]:,} | {h2['pct'][b]}% |")
    lines += ["", f"- 非缺失中累计：≤500 **{h2['le500_pct']}%**；≤1024 **{h2['le1024_pct']}%**；"
              f"≤1536 **{h2['le1536_pct']}%**（DSH 归一化 ≤500：{h2['dsh_le500_pct']}%）",
              f"- 描述长度中位数：{h2['median_len']} 字符", "",
              "## H3 字段白名单", "",
              "| 客户端 | 违规 | 占比 | 分母 |", "|---|---:|---:|---:|",
              f"| Claude/规范 | {r['H3_spec']['count']:,} | {r['H3_spec']['pct']}% | {r['H3_spec']['n']:,} |",
              f"| DSH | {r['H3_dsh']['count']:,} | {r['H3_dsh']['pct']}% | {r['H3_dsh']['n']:,} |", "",
              "## 加载与三方合规", "",
              f"- z1（DSH 可加载）：{r['z1']:,}（{r['z1_pct']}%）",
              f"- z2（规范/Claude 上传）：{r['z2']:,}（{r['z2_pct']}%）",
              f"- **三方合规：{r['three_way']:,}（{r['three_way_pct']}%）**", "",
              "## 描述质量 S1 / S2", "",
              "| 指标 | 定义 | 命中 | 占比 |", "|---|---|---:|---:|",
              f"| S1 | 写清何时该用 | {s['S1_positive']:,} | {s['S1_pct']}% |",
              f"| S2 | 写清何时不该用 | {s['S2_positive']:,} | {s['S2_pct']}% |",
              "", f"子集内：S1 {t['S1_pct']}%、S2 {t['S2_pct']}%（n={t['n_three_way']:,}）", "",
              "## 三方合规子集的四象限", "",
              "| 象限 | n | 占子集 |", "|---|---:|---:|"]
    n = t["n_three_way"]
    for k in ["S1_and_S2", "S1_only", "S2_only", "neither"]:
        v = t["quadrants"].get(k, 0)
        lines.append(f"| {k} | {v:,} | {round(100.0 * v / n, 2) if n else 0}% |")
    lines += ["", "> S1/S2 规则经 200 条人工金标验证：S1 F1=0.854（κ=0.738）、"
              "S2 F1=0.903（κ=0.849）；标注员间 κ：S1 0.769、S2 0.886。", ""]
    with open(os.path.join(args.out, "metrics_report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"\n[done] {os.path.join(args.out, 'metrics_report.md')}")


if __name__ == "__main__":
    main()
