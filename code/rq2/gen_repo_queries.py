"""为 600 个 target 各写 1 条 query（类型已在 targets_600.csv 里指定）。

规则：只读 target 正文；对照 catalog 竞争者正文保证唯一；真实英文第一人称；类型词数要求；
校验失败重试 2 次；失败写 failed.txt。
用法：python gen_repo_queries.py [--jobs 12] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import yaml

HERE = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
RUN = os.path.join(HERE, "task5_run")
API = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
META = re.compile(r"\b(skills?|SKILL\.md|description|catalog|model|activate)\b", re.I)
WORDS = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
LIMITS = {"explicit": (10, 30), "implicit": (10, 30), "terse": (3, 12)}

PROMPT = """You are writing user requests for a skill-routing benchmark. Below is one skill's SKILL.md body, \
and the other skills that are in the same catalog (for uniqueness checking only).

SKILL BODY:
__BODY__

OTHER CATALOG SKILLS (for uniqueness only):
__COMPETITORS__

Write exactly ONE English user request of type "__TYPE__" that should be handled by THIS skill.
- explicit: 10-30 words, naming the concrete artifact/tool/file type this skill handles.
- implicit: 10-30 words, describing only the user's goal/situation, without naming the tool.
- terse: 3-12 words, short and casual like a quick chat message.
Rules: realistic user voice (first person), based on the SKILL BODY only; it must be fulfillable ONLY by this \
skill (check the other catalog skills; if any of them could do it, rewrite); do not copy body sentences; \
do not use the words skill/skills/description/catalog/model; if unsure about uniqueness set "uncertain": 1.

Return ONLY JSON: {"query_type": "__TYPE__", "query": "...", "uncertain": 0}"""


def key():
    k = os.environ.get("DEEPSEEK_API_KEY")
    if k:
        return k
    d = yaml.safe_load(open(os.path.expanduser("~/.dsh/.credentials.yaml"), encoding="utf-8"))
    return d["refs"]["DEEPSEEK_API_KEY"]


def call(k, prompt):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0, "max_tokens": 300}).encode()
    for i in range(3):
        req = urllib.request.Request(API, data=body, headers={
            "Content-Type": "application/json", "Authorization": "Bearer " + k})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.load(r)
            return d["choices"][0]["message"]["content"]
        except Exception:
            time.sleep(1.5 * (i + 1))
    return ""


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    q = (d.get("query") or "").strip()
    t = (d.get("query_type") or "").strip().lower()
    return {"query_type": t, "query": q, "uncertain": int(d.get("uncertain", 0) or 0)}


def check(q, qtype, body):
    if q["query_type"] != qtype:
        return False, "type mismatch"
    wc = len(WORDS.findall(q["query"]))
    lo, hi = LIMITS[qtype]
    if not lo <= wc <= hi:
        return False, f"word count {wc}"
    if META.search(q["query"]):
        return False, "meta word"
    norm_q = " " + " ".join(WORDS.findall(q["query"].lower())) + " "
    norm_b = " " + " ".join(WORDS.findall(body.lower())) + " "
    if len(norm_q) > 20 and norm_q.strip() in norm_b:
        return False, "copied body sentence"
    return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(RUN, "queries_raw.jsonl"))
    ap.add_argument("--only-missing", action="store_true",
                    help="只生成 out 文件里还没有的 target（用于补跑）") 
    args = ap.parse_args()

    tgt = pd.read_csv(os.path.join(RUN, "targets_600.csv"))
    bodies = {json.loads(l)["content_hash"]: json.loads(l)
              for l in open(os.path.join(RUN, "targets_bodies.jsonl"), encoding="utf-8")}
    cats = {json.loads(l)["content_hash"]: json.loads(l)
            for l in open(os.path.join(RUN, "catalogs_600.jsonl"), encoding="utf-8")}
    jobs = list(tgt.itertuples(index=False))
    mode = "w"
    if args.only_missing and os.path.exists(args.out):
        have = {json.loads(l)["content_hash"] for l in open(args.out, encoding="utf-8") if l.strip()}
        jobs = [j for j in jobs if j.content_hash not in have]
        mode = "a"
        print(f"only-missing: {len(jobs)} to generate")
    if args.limit:
        jobs = jobs[: args.limit]

    k = key()
    t0 = time.time()

    def work(row):
        b = bodies.get(row.content_hash, {})
        c = cats.get(row.content_hash, {})
        comp_txt = "\n".join(f"- {x['name']}: {x['body'][:900]}" for x in c.get("competitors", []))
        prompt = (PROMPT.replace("__BODY__", b.get("body", "")[:3500])
                  .replace("__COMPETITORS__", comp_txt or "(none)")
                  .replace("__TYPE__", row.query_type))
        for _ in range(3):
            text = call(k, prompt)
            q = parse(text)
            if q:
                ok, why = check(q, row.query_type, b.get("body", ""))
                if ok:
                    return row, q, why
        return row, None, why if "why" in dir() else "parse/validate failed"

    fails = []
    with open(args.out, "w", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for i, (row, q, why) in enumerate(ex.map(work, jobs)):
            if not q:
                fails.append(row.content_hash)
                print(f"  FAIL {row.content_hash[:10]} {why}", flush=True)
                continue
            fh.write(json.dumps({"content_hash": row.content_hash,
                                 "query_type": row.query_type,
                                 "query": q["query"], "uncertain": q["uncertain"]},
                                ensure_ascii=False) + "\n")
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    if fails:
        open(args.out + ".failed.txt", "w", encoding="utf-8").write("\n".join(fails) + "\n")
    print(f"done={len(jobs)} failed={len(fails)} -> {args.out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
