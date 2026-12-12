"""计算 脚本(rule) 与 LLM(AI) 在同一 200 条金标样本上的 κ / 一致率 / 混淆矩阵。"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

HERE = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
GOLD = os.path.join(HERE, "gold", "gold_200_final_v2.xlsx")
AI = os.path.join(HERE, "ai_labels_200.csv")
R150 = os.path.join(HERE, "s_rule_labels_150.csv")
R400 = os.path.join(HERE, "s_rule_labels_400_v2.csv")


def kappa(a, b):
    labels = sorted(set(a) | set(b))
    tab = pd.crosstab(pd.Series(a), pd.Series(b)).reindex(index=labels, columns=labels, fill_value=0)
    n = tab.values.sum()
    po = float(np.trace(tab.values)) / n
    pe = float(np.dot(tab.sum(axis=1).values / n, tab.sum(axis=0).values / n))
    return (po - pe) / (1 - pe) if (1 - pe) else float("nan"), po


def block(ref, pred):
    t, p = ref.astype(int), pred.astype(int)
    tp = int(((t == 1) & (p == 1)).sum()); fp = int(((t == 0) & (p == 1)).sum())
    fn = int(((t == 1) & (p == 0)).sum()); tn = int(((t == 0) & (p == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else float("nan")
    k, po = kappa(t.tolist(), p.tolist())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "accuracy": round((tp + tn) / len(t), 4), "kappa": round(k, 4), "raw_agreement": round(po, 4)}


def main():
    g = pd.read_excel(GOLD)
    g["idx"] = np.arange(1, len(g) + 1)
    g["content_hash"] = g["content_hash"].astype(str)
    ai = pd.read_csv(AI)
    rules = pd.concat([pd.read_csv(R150), pd.read_csv(R400)])[
        ["content_hash", "S1_rule", "S2_rule"]].drop_duplicates("content_hash")
    rules["content_hash"] = rules["content_hash"].astype(str)
    df = g.merge(ai, on="idx", how="left").merge(rules, on="content_hash", how="left")
    print("n", len(df), "missing ai", int(df.S1_ai.isna().sum()), "missing rule", int(df.S1_rule.isna().sum()))
    df = df.dropna(subset=["S1_ai", "S1_rule"])
    out = {"n": len(df)}
    for d in ["S1", "S2"]:
        out[f"{d}_ai_vs_rule"] = block(df[f"{d}_rule"], df[f"{d}_ai"])
        out[f"{d}_rule_vs_gold"] = block(df[f"{d}_gold"], df[f"{d}_rule"])
        out[f"{d}_ai_vs_gold"] = block(df[f"{d}_gold"], df[f"{d}_ai"])
        out[f"{d}_ai_rule_disagree"] = int((df[f"{d}_ai"] != df[f"{d}_rule"]).sum())
        both_wrong = int(((df[f"{d}_rule"] != df[f"{d}_gold"]) & (df[f"{d}_ai"] != df[f"{d}_gold"])).sum())
        out[f"{d}_both_wrong"] = both_wrong
        out[f"{d}_rule_only_wrong"] = int(((df[f"{d}_rule"] != df[f"{d}_gold"]) & (df[f"{d}_ai"] == df[f"{d}_gold"])).sum())
        out[f"{d}_ai_only_wrong"] = int(((df[f"{d}_ai"] != df[f"{d}_gold"]) & (df[f"{d}_rule"] == df[f"{d}_gold"])).sum())
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(os.path.join(HERE, "gold", "ai_vs_rule_kappa.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
