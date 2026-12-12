#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""s12_rules.py — S1 / S2 规则标注（RQ1 的描述质量指标）

S1（when-to-use）：description 是否写清"什么时候该用这个 skill"
S2（when-not-to-use）：description 是否写清"什么时候不该用"

规则来源与验证：见论文 §3（规则由人工标注集验证，S1 F1≈0.85，S2 F1≈0.88）。
实现细节：
  - S1：正则命中任意一个"触发语"即 S1=1；
  - S2：先命中否定/排除语，再排除"执行约束"（"do not delete production"这类不是范围排除），
    空描述 / 占位符（todo、tbd、{{...}}）一律 S1=S2=0；
  - 语言脚本（cjk/cyrillic/arabic/latin）只用于分层统计，不参与判定。

用法：
  python s12_rules.py --base skill_base_v5.parquet --out rq1_s12 [--no-table]

输入 parquet 需含：content_hash, description（可选 location_class / is_english）
输出：
  s12_labels.parquet   content_hash, S1_rule, S2_rule
  s12_summary.json     总体 / 按语种 / 按位置类型 / 长度分桶 的比例
  s12_table.md         可直接进论文的表
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np
import pandas as pd

S1_PATTERNS = [
    r"\buse when\b", r"\buse this skill when\b", r"\buse it when\b", r"\bused when\b",
    r"\bused for\b", r"\bwhen to use\b", r"\bwhen the user\b", r"\bwhen a user\b",
    r"\bwhen users\b", r"\bwhen user\b", r"\bwhen working\b", r"\bwhen handling\b",
    r"\bwhen dealing\b", r"\bwhen asked\b", r"\bwhen you (need|want|are|have|work)\b",
    r"\bwhen they\b", r"\bwhen someone\b", r"\bwhen the task\b",
    r"\bwhen the (request|prompt|conversation)\b", r"\bwhen there\b",
    r"\bwhen (building|creating|reviewing|debugging|testing|refactoring|writing|updating|"
    r"editing|installing|deploying|configuring|analyzing|migrating|adding|fixing|running|using)\b",
    r"\bappropriate when\b", r"\bsuitable when\b", r"\bpreferred for\b", r"\bbest for\b",
    r"\bideal for\b", r"\bintended for\b", r"\bdesigned for\b",
    r"\bfor tasks (like|such as|that|involving)\b",
    r"\bfor (requests|queries) (like|such as|about|involving)\b",
    r"\bwhen the user asks\b", r"\bif the user\b", r"\bwhen needed\b", r"\bwhen necessary\b",
    r"\bwhen:\s", r"\bactivate(d)? when\b", r"\bread (this|the) skill when\b",
    r"\bshould be (used|invoked) when\b", r"\bwhen [a-z]+ing\b",
    r"\btrigger(ed|s|ing)?\b", r"\binvoke\b",
]
S1_RE = "|".join(S1_PATTERNS)

S2_PATTERNS = [
    r"\bnot for\b", r"\bnot intended for\b", r"\bnot suitable for\b", r"\bnot designed for\b",
    r"\bnot meant for\b", r"\bnot recommended for\b", r"\bdo not use\b", r"\bdon't use\b",
    r"\bnever use\b", r"\bavoid using\b", r"\bexcept (?:when|for|if)\b", r"\bnot applicable\b",
    r"\bshould not be used\b", r"\bnot to be used\b",
]
S2_RE = "|".join(S2_PATTERNS)
EXEC_CONSTRAINT = re.compile(
    r"(?:sudo|rm\s+-rf|delete|remove|modify|overwrite|force|--force|production|secrets?|"
    r"credentials?|passwords?|git\s+push)", re.IGNORECASE
)
S2_TAIL = re.compile(rf"(?:{S2_RE})(.{{0,40}})", re.IGNORECASE | re.DOTALL)

CJK = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")
CYR = re.compile(r"[\u0400-\u04ff]")
ARAB = re.compile(r"[\u0600-\u06ff]")
PLACEHOLDER = re.compile(r"^\s*(\{\{.*\}\}|todo|tbd|n/?a|placeholder|xxx+)\s*$", re.IGNORECASE)


def pct(a, b):
    return round(100.0 * float(a) / b, 2) if b else 0.0


def main():
    ap = argparse.ArgumentParser(description="S1/S2 规则标注")
    ap.add_argument("--base", required=True, help="parquet: content_hash, description[, location_class, is_english]")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--no-table", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    b = pd.read_parquet(args.base)
    need = {"content_hash", "description"}
    if not need.issubset(b.columns):
        raise SystemExit(f"输入缺少列：{need - set(b.columns)}")
    desc = b["description"].fillna("").astype(str)

    s1 = desc.str.contains(S1_RE, case=False, regex=True, na=False)
    s2_raw = desc.str.contains(S2_RE, case=False, regex=True, na=False)
    tail = desc.str.extract(S2_TAIL)[0]
    known = tail.isna()
    tail_ok = ~tail.fillna("").str.contains(EXEC_CONSTRAINT)
    s2 = s2_raw & (known | tail_ok)

    empty = desc.str.len() == 0
    placeholder = desc.str.match(PLACEHOLDER, na=False)
    s1 = pd.Series(np.where(empty | placeholder, False, s1), index=b.index)
    s2 = pd.Series(np.where(empty | placeholder, False, s2), index=b.index)

    out = b[["content_hash"]].copy()
    out["S1_rule"] = s1.astype(int)
    out["S2_rule"] = s2.astype(int)
    out.to_parquet(os.path.join(args.out, "s12_labels.parquet"), index=False)

    n = len(out)
    summary = {
        "n": int(n),
        "S1_positive": int(out.S1_rule.sum()), "S1_pct": pct(out.S1_rule.sum(), n),
        "S2_positive": int(out.S2_rule.sum()), "S2_pct": pct(out.S2_rule.sum(), n),
        "both": int(((out.S1_rule == 1) & (out.S2_rule == 1)).sum()),
        "neither": int(((out.S1_rule == 0) & (out.S2_rule == 0)).sum()),
    }
    if "location_class" in b.columns:
        summary["by_location_class"] = {
            str(k): {"n": int(len(g)), "S1_pct": pct(g.S1_rule.sum(), len(g)),
                     "S2_pct": pct(g.S2_rule.sum(), len(g))}
            for k, g in out.groupby(b["location_class"].values)
        }
    if "is_english" in b.columns:
        eng = b["is_english"].fillna(0).astype(int) == 1
        for label, mask in [("english", eng), ("non_english", ~eng)]:
            if mask.any():
                g = out[mask.values]
                summary[f"{label}_s1_pct"] = pct(g.S1_rule.sum(), len(g))
                summary[f"{label}_s2_pct"] = pct(g.S2_rule.sum(), len(g))
                summary[f"{label}_n"] = int(len(g))

    with open(os.path.join(args.out, "s12_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=1))

    if not args.no_table:
        lines = ["# S1/S2 描述质量指标", "",
                 "| 指标 | 定义 | 命中 | 占比 |", "|---|---|---:|---:|",
                 f"| S1 | 描述写清何时该用（when-to-use） | {summary['S1_positive']:,} | {summary['S1_pct']}% |",
                 f"| S2 | 描述写清何时不该用（when-not-to-use） | {summary['S2_positive']:,} | {summary['S2_pct']}% |",
                 "", f"样本 n = {n:,}；S1&S2 = {summary['both']:,}，两者皆无 = {summary['neither']:,}。"]
        with open(os.path.join(args.out, "s12_table.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
