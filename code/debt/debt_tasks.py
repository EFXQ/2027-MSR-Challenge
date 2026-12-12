import json, os, re
W = r"D:\System\File\deepseek-harness\default-workspace\gitskills_annotation"
OUT = os.path.join(W, "debt_run")
WS = re.compile(r"\s+")
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def render(n, d):
    s = WS.sub(" ", str(d)).strip(); raw = s.encode("utf-16-le")
    if len(raw) > 2*1536:
        s = raw[:2*1533].decode("utf-16-le", errors="surrogatepass") + "..."
    return f"- {n}: {s}"
meta = {r["content_hash"]: r for r in jl(os.path.join(OUT, "targets_meta.jsonl"))}
q = {r["content_hash"]: r["query"] for r in jl(os.path.join(OUT, "queries.jsonl"))}
cats = jl(os.path.join(OUT, "catalogs.jsonl"))
for cond in ["repo", "domain", "random", "crowded"]:
    tasks = []
    for c in cats:
        if c["condition"] != cond: continue
        h = c["content_hash"]
        if h not in q or h not in meta: continue
        cat = "\n".join(render(e["name"], e["description"]) for e in c["entries"])
        system = ("You are an AI coding agent. The following skills are available in your skill catalog. "
                  "Each entry shows the skill name and its description.\n\n"
                  f"<available_skills>\n{cat}\n</available_skills>\n\n"
                  "When a skill from the catalog fits the user's request, you should use it. "
                  "The catalog descriptions are the only way you learn when a skill applies.")
        user = (f"{q[h]}\n\nWhich skill from the catalog would you use for this request? "
                "Reply with the skill name exactly as listed, and nothing else. "
                "If no listed skill applies, reply with: none")
        tasks.append({"task_id": f"{h}|{cond}|debt", "content_hash": h, "condition": cond,
                      "renderer": "claude", "n_candidates": len(c["entries"]),
                      "target_position": c["target_position"], "target_name": meta[h]["name"],
                      "query": q[h], "D": meta[h]["D"], "system": system, "user": user})
    with open(os.path.join(OUT, f"tasks_{cond}.jsonl"), "w", encoding="utf-8") as fh:
        for t in tasks: fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(cond, len(tasks))
