"""通用路由测试 runner（任意 OpenAI 兼容 API：DeepSeek / OpenAI / Kimi / 本地 vLLM…）。

用法：
  python run_routing.py --tasks tasks.jsonl --out results.jsonl --jobs 8 \
      --api-base https://api.deepseek.com --model deepseek-chat --key-env DEEPSEEK_API_KEY

参数都可省略，默认是 DeepSeek。换模型只改 --api-base / --model / --key-env 三个参数。
不支持的平台（Claude/ChatGPT 网页版）：直接把 tasks.jsonl 里每条的 system+user 贴进对话，
把回复按 results.jsonl 的字段手工记录（或先记到 CSV，这里给 --manual-csv 读入）。

结果字段：task_id / content_hash / query_type / renderer / target_name / answer / raw / correct / model / ok
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ANS_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{1,80}")


def load_key(env_name: str) -> str:
    key = os.environ.get(env_name)
    if key:
        return key
    creds = os.path.expanduser("~/.dsh/.credentials.yaml")
    if os.path.exists(creds):
        try:
            import yaml
            d = yaml.safe_load(open(creds, encoding="utf-8"))
            if env_name in (d.get("refs") or {}):
                return d["refs"][env_name]
        except Exception:
            pass
    raise SystemExit(f"找不到 API key：请设置环境变量 {env_name}")


def call(args, key, system, user):
    body = json.dumps({
        "model": args.model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": 0,
        "max_tokens": 24,
    }).encode()
    last = ""
    for attempt in range(3):
        req = urllib.request.Request(
            args.api_base.rstrip("/") + "/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.load(r)
            return {"ok": True, "text": d["choices"][0]["message"]["content"].strip(),
                    "model": d.get("model", args.model)}
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read()[:200].decode('utf-8', 'ignore')}"
            time.sleep(2 * (attempt + 1))
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    return {"ok": False, "text": "", "model": args.model, "error": last}


def normalize(text: str) -> str:
    t = text.strip().strip("`'\"").splitlines()[0].strip() if text.strip() else ""
    m = ANS_RE.search(t.rstrip(".:;"))
    return (m.group(0).lower() if m else t.lower())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="tasks.jsonl")
    ap.add_argument("--out", default="results.jsonl")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--api-base", default="https://api.deepseek.com",
                    help="OpenAI 兼容 API 的 base URL")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--key-env", default="DEEPSEEK_API_KEY", help="存放 key 的环境变量名")
    ap.add_argument("--manual-csv", default="",
                    help="手工记录模式：从 CSV 读 task_id,answer_raw（模型在网页里跑时用）")
    args = ap.parse_args()

    tasks = [json.loads(l) for l in open(args.tasks, encoding="utf-8")]
    tasks = tasks[args.offset:]
    if args.limit:
        tasks = tasks[: args.limit]

    if args.manual_csv:
        rows = {r["task_id"]: r for r in csv.DictReader(open(args.manual_csv, encoding="utf-8-sig"))}
        with open(args.out, "w", encoding="utf-8") as fh:
            for t in tasks:
                r = rows.get(t["task_id"], {})
                raw = r.get("answer_raw", "")
                ans = normalize(raw) if raw else ""
                fh.write(json.dumps({
                    "task_id": t["task_id"], "content_hash": t["content_hash"],
                    "query_type": t["query_type"], "renderer": t["renderer"],
                    "target_name": t["target_name"], "answer": ans, "raw": raw,
                    "correct": int(ans == t["target_name"].lower()),
                    "model": r.get("model", "manual"), "ok": int(bool(raw)), "error": "",
                }, ensure_ascii=False) + "\n")
        print(f"manual mode: {len(tasks)} rows -> {args.out}")
        return

    key = load_key(args.key_env)
    print(f"tasks={len(tasks)} model={args.model} api={args.api_base} jobs={args.jobs}", flush=True)
    done = 0
    t0 = time.time()
    with open(args.out, "w", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(call, args, key, t["system"], t["user"]): t for t in tasks}
        for fut, t in futs.items():
            r = fut.result()
            ans = normalize(r.get("text", "")) if r["ok"] else ""
            fh.write(json.dumps({
                "task_id": t["task_id"], "content_hash": t["content_hash"],
                "query_type": t["query_type"], "renderer": t["renderer"],
                "target_name": t["target_name"], "answer": ans, "raw": r.get("text", ""),
                "correct": int(ans == t["target_name"].lower()),
                "model": r.get("model", ""), "ok": int(r["ok"]), "error": r.get("error", ""),
            }, ensure_ascii=False) + "\n")
            done += 1
            if done % 100 == 0:
                print(f"  {done}/{len(tasks)} {time.time()-t0:.0f}s", flush=True)
    print(f"done={done} out={args.out} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
