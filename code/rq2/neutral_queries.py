"""生成"中性 query"：只读 target 正文、不给竞争者、不要求唯一，用于检验 query 生成方式的影响。"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import yaml

W = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
OUT = os.path.join(W, "neutral_run")
API = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
WORDS = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
META = re.compile(r"\b(skills?|SKILL\.md|description|catalog|model|activate)\b", re.I)

PROMPT = """You are writing user requests for a skill-routing benchmark. Below is one skill's body.

SKILL BODY:
__BODY__

Write exactly ONE realistic English user request that this skill should handle.
Rules: use only the body; 8-30 words; first person or imperative, like a real user typing;
do not copy sentences from the body; do not use the words skill/skills/description/catalog/model;
do not mention the skill's name.
Return ONLY JSON: {"query": "..."}"""


def key():
    d = yaml.safe_load(open(os.path.expanduser("~/.dsh/.credentials.yaml"), encoding="utf-8"))
    return d["refs"]["DEEPSEEK_API_KEY"]


def call(k, prompt):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0, "max_tokens": 200}).encode()
    last = None
    for i in range(3):
        req = urllib.request.Request(API, data=body, headers={
            "Content-Type": "application/json", "Authorization": "Bearer " + k})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001
            last = type(e).__name__
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(last or "failed")


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return ""
    try:
        return str(json.loads(m.group(0)).get("query") or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def main():
    os.makedirs(OUT, exist_ok=True)
    bodies = {r["content_hash"]: r["body"] for r in
              (json.loads(l) for l in open(os.path.join(W, "task5_run", "targets_bodies.jsonl"), encoding="utf-8") if l.strip())}
    targets = [l.strip() for l in open(os.path.join(W, "task5_run", "targets_600.csv"), encoding="utf-8")][1:]
    ids = [line.split(",")[0] for line in targets if line.strip()]
    k = key()
    out = os.path.join(OUT, "queries_neutral_raw.jsonl")
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["content_hash"] for l in open(out, encoding="utf-8") if l.strip()}
    pending = [h for h in ids if h not in done]
    print("targets", len(ids), "pending", len(pending))

    def work(h):
        body = bodies.get(h, "")
        prompt = PROMPT.replace("__BODY__", body[:3500])
        for _ in range(3):
            q = parse(call(k, prompt))
            if q and 8 <= len(WORDS.findall(q)) <= 30 and not META.search(q) and "\n" not in q:
                return {"content_hash": h, "query": q}
        return None

    with open(out, "a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=12) as ex:
        if pending:
            r = work(pending[0])
            if r:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            for r in ex.map(work, pending[1:]):
                if r:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fh.flush()
    rows = [json.loads(l) for l in open(out, encoding="utf-8") if l.strip()]
    print("kept", len(rows), "/", len(ids))


if __name__ == "__main__":
    main()
