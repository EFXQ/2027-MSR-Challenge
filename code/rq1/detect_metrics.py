#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""detect_metrics.py — SKILL.md 接口债检测脚本（Claude/开放规范版 + DeepSeek Harness 版）

本脚本按两份检查清单逐条检测，输出 0 = 无债 / 1 = 有债，并给出 z1 / z2 两个“能否加载”指示：

  Claude / 开放规范版（H指标检查清单.md）
    H1_spec : front matter 可解析；name 存在、1–64、kebab-case、与目录名一致；
              description 存在、1–1024
    H2_spec : len(description) + len(when_to_use) > 1536（Claude 技能列表截断上限）
    H3_spec : front matter 的 key 超出 {name, description, license, compatibility,
              metadata, allowed-tools}

  DeepSeek Harness 版（H指标检查清单_DSH版.md）
    H1_dsh  : front matter 可解析；name 为 kebab-case（无长度上限）；description 非空；
              调用开关 disable-model-invocation / user-invocable 值合法；
              未使用废弃驼峰键 disableModelInvocation / modelInvocable / userInvocable
    H2_dsh  : len(normalize(description)) > catalogDescriptionMaxLength（默认 500）
    H3_dsh  : front matter 的 key 超出 {name, description, whenToUse, metadata,
              disable-model-invocation, user-invocable}

  加载指示
    z1 : name + description 满足 DSH 加载条件（kebab 名、description 非空，无长度上限）
    z2 : name + description 满足规范/Claude 上传口径（kebab 名 ≤64、description 1–1024）
         注意：Claude Code 本地加载并不校验这些字段（字段全可选、未知字段忽略、YAML 失败
         也照加载，见 code.claude.com/docs/en/skills），z2 对应的是上传 claude.ai / Skills API
         打包时的规范校验。

长度口径
  两个 harness 都是 JS/TS 实现，长度按 UTF-16 code unit 计（js_len），与 Python len 在
  BMP 字符上一致，仅星形面（emoji）差异为 2；本脚本统一使用 js_len。

用法
  # 1) 数据集模式：扫描 GitSkills artifacts（每条不同内容一行，dedup_primary == 1）
  python detect_metrics.py dataset ^
      --artifacts "D:\datasets\gitskills\data\artifacts" ^
      --base rq1/skill_base_v5.parquet ^
      --out . --catalog-cap 500

  # 2) 文件系统模式：按 DSH 的发现规则扫描真实 skill 根目录（深度 1）
  python detect_metrics.py fs --roots ".dsh/skills,~/.dsh/skills,~/.agents/skills" --out .

  # 3) 自检（不需要数据）
  python detect_metrics.py selftest

输出（dataset 模式，--out 目录下）
  h_metrics_full.parquet   每行一个 skill 内容：z1/z2 + 两套 H 指标 + 明细字段
  z1_z2_labels.parquet     仅 content_hash + z1 + z2
  z1_z2_labels.csv         同上（utf-8-sig，便于 Excel / pandas 直接读）
  z1_z2_检测结果.xlsx        summary 说明页 + z1_z2 分表（Excel 单表上限 1,048,576 行）
  z1_z2_report.md           统计报告（表格可直接进论文）
  z1_z2_summary.json        机器可读统计

依赖：pandas, pyarrow, PyYAML, XlsxWriter（写 Excel；缺失时退回 openpyxl）
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import posixpath
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import yaml

# --------------------------------------------------------------------------------------
# 规则常量（与两份清单一一对应）
# --------------------------------------------------------------------------------------
KEBAB_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
WS_RE = re.compile(r"\s+")
FM_OPEN_RE = re.compile(r"^---[ \t]*\r?\n")
FM_BODY_RE = re.compile(r"^---[ \t]*\r?\n(.*?)(?:\r?\n---[ \t]*(?:\r?\n|$))", re.S)
# front matter 用与 harness 一致的真实 YAML 类型解析：
# YAML 的 yes/no/on/off 会变成 bool（DSH 接受），name: 123 会变成 int（DSH 报错丢弃）。
# 有 libyaml 时用 C 解析器，速度约快一个数量级，语义与 SafeLoader 相同。
FM_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

# 规范允许的 front matter key（H3_spec）
SPEC_KEYS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
# DSH 支持的 front matter key（H3_dsh）
DSH_KEYS = {"name", "description", "whenToUse", "metadata",
            "disable-model-invocation", "user-invocable"}
# DSH 会直接报错丢弃的废弃驼峰键
DSH_LEGACY_KEYS = ("disableModelInvocation", "modelInvocable", "userInvocable")
# DSH 调用开关接受的布尔写法（不区分大小写；YAML 布尔 true/false 也接受）
BOOL_TRUE = {"true", "yes", "on", "1"}
BOOL_FALSE = {"false", "no", "off", "0"}

EXCEL_MAX_DATA_ROWS = 1_000_000  # 单 sheet 上限 1,048,576 行（含表头），留余量

FIELDS = [
    "content_hash", "name", "location_class", "filename", "dir_name",
    "fm_ok",
    "z1", "z2", "z1_full", "z2_strict",
    "h1_spec", "h1_spec_reasons", "h2_spec", "h3_spec", "h3_spec_keys",
    "h1_dsh", "h1_dsh_reasons", "h2_dsh", "h3_dsh", "h3_dsh_keys",
    "name_len", "desc_len", "desc_norm_len", "when_len", "n_keys", "keys_all",
    "invoke_model", "invoke_user", "legacy_keys", "discovery_case_risk",
]


# --------------------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------------------
def js_len(s) -> int:
    """JS 字符串长度（UTF-16 code unit 数），与 `s.length` 一致。"""
    if not isinstance(s, str) or not s:
        return 0
    if s.isascii():          # 快路径：纯 ASCII 时两者相等
        return len(s)
    return len(s.encode("utf-16-le")) // 2


def normalize_ws(s: str) -> str:
    """DSH catalogDescription 的归一化：空白折叠为单个空格 + trim。"""
    if not isinstance(s, str):
        return ""
    return WS_RE.sub(" ", s).strip()


def parse_bool(v):
    """DSH 调用开关取值解析。

    Returns: (ok, bool_value)
    接受：YAML 布尔、整数 0/1、字符串 true/false/yes/no/on/off/1/0（不区分大小写）。
    """
    if isinstance(v, bool):
        return True, v
    if isinstance(v, int) and v in (0, 1):
        return True, bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in BOOL_TRUE:
            return True, True
        if s in BOOL_FALSE:
            return True, False
    return False, None


def parse_frontmatter(content):
    """解析 front matter。

    Returns: (fm: dict | None, ok: bool)
    规则（两份清单共用）：文件第一行必须是 `---`（BOM 也算不合格），
    之后能被 YAML 解析成映射，否则 ok=False。
    """
    if not isinstance(content, str) or not content:
        return None, False
    if not FM_OPEN_RE.match(content):
        return None, False
    m = FM_BODY_RE.match(content)
    if not m:
        return None, False
    try:
        fm = yaml.load(m.group(1), Loader=FM_LOADER)
    except Exception:
        return None, False
    if not isinstance(fm, dict):
        return None, False
    return fm, True


@dataclass(frozen=True)
class Cfg:
    catalog_cap: int = 500      # DSH catalogDescriptionMaxLength
    when_budget: int = 1536     # Claude description + when_to_use 截断上限
    desc_max: int = 1024        # 规范 description 上限
    name_max: int = 64          # 规范 name 上限


# --------------------------------------------------------------------------------------
# 单条 skill 的核心检测
# --------------------------------------------------------------------------------------
def _add(lst, item):
    if item not in lst:
        lst.append(item)


def analyze_frontmatter(fm, fm_ok, dir_name, filename, cfg: Cfg) -> dict:
    """把已解析的 front matter 变成一行指标。dir_name 仅目录包有意义，可传 ''。"""
    fm = fm if isinstance(fm, dict) else {}
    keys = sorted({str(k) for k in fm.keys()})
    keyset = set(keys)

    raw_name = fm.get("name")
    raw_desc = fm.get("description")
    name = raw_name if isinstance(raw_name, str) else ""
    desc = raw_desc if isinstance(raw_desc, str) else ""
    raw_when = fm.get("when_to_use")      # Claude 扩展字段（蛇形）
    when_snake = raw_when if isinstance(raw_when, str) else ""
    raw_when_camel = fm.get("whenToUse")  # DSH 字段（驼峰，不进目录）

    # ---------------- H1 规范版 ----------------
    rs = []
    if not fm_ok:
        _add(rs, "invalid_front_matter")
    if "name" not in keyset:
        _add(rs, "name_missing")
    elif not name or not KEBAB_RE.match(name) or not (1 <= js_len(name) <= cfg.name_max):
        _add(rs, "name_invalid")
    if name and dir_name and name != dir_name:
        _add(rs, "name_dir_mismatch")
    if "description" not in keyset:
        _add(rs, "description_missing")
    elif not desc:
        _add(rs, "description_invalid")
    elif js_len(desc) > cfg.desc_max:
        _add(rs, "description_over_1024")
    h1_spec = int(bool(rs))

    # ---------------- H1 DSH 版 ----------------
    rd = []
    if not fm_ok:
        _add(rd, "invalid_front_matter")
    if "name" not in keyset:
        _add(rd, "name_missing")
    elif not name or not KEBAB_RE.match(name):
        _add(rd, "name_invalid")
    if "description" not in keyset:
        _add(rd, "description_missing")
    elif not desc:
        _add(rd, "description_invalid")

    invoke_model = 1
    invoke_user = 1
    if fm_ok:
        for k, attr in (("disable-model-invocation", "model"),
                        ("user-invocable", "user")):
            if k not in fm:
                continue
            ok, val = parse_bool(fm[k])
            if not ok:
                _add(rd, "invalid_invocation")
            elif attr == "model":
                invoke_model = int(val)
            else:
                invoke_user = int(val)
        legacy = [k for k in DSH_LEGACY_KEYS if k in fm]
        if legacy:
            _add(rd, "legacy_invocation_key")
    else:
        legacy = []
    h1_dsh = int(bool(rd))

    # ---------------- z1 / z2（只看 name + description） ----------------
    name_ok_dsh = bool(name) and bool(KEBAB_RE.match(name))
    desc_ok = bool(desc)
    z1 = int(fm_ok and name_ok_dsh and desc_ok)
    z2 = int(z1 and js_len(name) <= cfg.name_max and 1 <= js_len(desc) <= cfg.desc_max)

    # ---------------- H2 / H3 ----------------
    desc_norm_len = js_len(normalize_ws(desc))
    h2_spec = -1 if not fm_ok else int(js_len(desc) + js_len(when_snake) > cfg.when_budget)
    # DSH 清单约定：H1=1 时 H2 无法计算（null）
    h2_dsh = -1 if h1_dsh else int(desc_norm_len > cfg.catalog_cap)

    if fm_ok:
        spec_bad = [k for k in keys if k not in SPEC_KEYS]
        dsh_bad = [k for k in keys if k not in DSH_KEYS]
        h3_spec = int(bool(spec_bad))
        h3_dsh = int(bool(dsh_bad))
    else:
        spec_bad, dsh_bad = [], []
        h3_spec = h3_dsh = -1

    discovery_case_risk = int(filename.lower() == "skill.md" and filename != "SKILL.md")

    return {
        "name": name,
        "fm_ok": int(bool(fm_ok)),
        "z1": z1,
        "z2": z2,
        "z1_full": int(h1_dsh == 0),
        "z2_strict": int(h1_spec == 0),
        "h1_spec": h1_spec,
        "h1_spec_reasons": "|".join(rs),
        "h2_spec": h2_spec,
        "h3_spec": h3_spec,
        "h3_spec_keys": ",".join(spec_bad),
        "h1_dsh": h1_dsh,
        "h1_dsh_reasons": "|".join(rd),
        "h2_dsh": h2_dsh,
        "h3_dsh": h3_dsh,
        "h3_dsh_keys": ",".join(dsh_bad),
        "name_len": js_len(name),
        "desc_len": js_len(desc),
        "desc_norm_len": desc_norm_len,
        "when_len": js_len(when_snake) + js_len(raw_when_camel if isinstance(raw_when_camel, str) else ""),
        "n_keys": len(keys),
        "keys_all": "|".join(keys),
        "invoke_model": invoke_model,
        "invoke_user": invoke_user,
        "legacy_keys": ",".join(legacy),
        "discovery_case_risk": discovery_case_risk,
    }


def analyze_content(content, dir_name, filename, cfg: Cfg) -> dict:
    fm, ok = parse_frontmatter(content)
    return analyze_frontmatter(fm, ok, dir_name, filename, cfg)


# --------------------------------------------------------------------------------------
# 模式 1：数据集扫描（GitSkills artifacts，一行 = 一种不同内容）
# --------------------------------------------------------------------------------------
def _posix_dirname(p: str) -> str:
    d = posixpath.dirname(p or "")
    return posixpath.basename(d) if d else ""


def _scan_one_part(job):
    """扫描一个 parquet part，返回一行一个 skill 内容的 DataFrame（供单进程/多进程复用）。"""
    import pandas as pd

    part, cfg_dict, max_rows = job
    cfg = Cfg(**cfg_dict)
    df = pd.read_parquet(
        part,
        columns=["file_sha", "content", "path", "filename", "location_class"],
        filters=[("dedup_primary", "=", 1)],
    )
    if max_rows:
        df = df.head(max_rows)
    recs = []
    for r in df.itertuples(index=False):
        rec = analyze_content(r.content, _posix_dirname(r.path), r.filename or "", cfg)
        rec["content_hash"] = r.file_sha
        rec["location_class"] = r.location_class if isinstance(r.location_class, str) else "unknown"
        rec["filename"] = r.filename if isinstance(r.filename, str) else ""
        rec["dir_name"] = _posix_dirname(r.path)
        recs.append(rec)
    return pd.DataFrame(recs, columns=FIELDS)


def scan_dataset(args, cfg: Cfg):
    import pandas as pd

    parts = sorted(glob.glob(os.path.join(args.artifacts, "*.parquet")))
    if not parts:
        raise SystemExit(f"没有找到 parquet 文件：{args.artifacts}")
    if args.max_parts:
        parts = parts[: args.max_parts]
    jobs = max(1, int(getattr(args, "jobs", 1) or 1))
    max_rows = args.max_rows
    print(f"[scan] parts={len(parts)} jobs={jobs} cfg={cfg}", flush=True)

    cfg_dict = {"catalog_cap": cfg.catalog_cap, "when_budget": cfg.when_budget,
                "desc_max": cfg.desc_max, "name_max": cfg.name_max}
    work = [(p, cfg_dict, max_rows) for p in parts]

    frames = []
    t0 = time.time()
    rows_total = 0
    if jobs == 1:
        results = (_scan_one_part(w) for w in work)
    else:
        from concurrent.futures import ProcessPoolExecutor
        executor = ProcessPoolExecutor(max_workers=jobs)
        results = executor.map(_scan_one_part, work)

    try:
        for i, part_df in enumerate(results):
            frames.append(part_df)
            rows_total += len(part_df)
            print(f"[scan] {i + 1}/{len(parts)} {os.path.basename(parts[i])} "
                  f"rows={len(part_df):,} total={rows_total:,} {time.time() - t0:.0f}s", flush=True)
            if max_rows and rows_total >= max_rows:
                break
    finally:
        if jobs > 1:
            executor.shutdown(wait=False, cancel_futures=True)

    if not frames:
        raise SystemExit("扫描结果为空")
    metrics = pd.concat(frames, ignore_index=True)
    del frames
    print(f"[scan] done rows={len(metrics):,} unique_hash={metrics['content_hash'].nunique():,} "
          f"{time.time() - t0:.0f}s", flush=True)

    # 可选：并入旧 base 的 is_english / 旧 H1，便于对照与语种分层
    old_h1 = None
    if args.base and os.path.exists(args.base):
        base_cols = pd.read_parquet(args.base, columns=None).columns  # 先看有哪些列
        want = [c for c in ("content_hash", "is_english", "h1") if c in base_cols]
        if "content_hash" in want and len(want) > 1:
            base = pd.read_parquet(args.base, columns=want)
            base = base.drop_duplicates("content_hash").set_index("content_hash")
            metrics["is_english"] = metrics["content_hash"].map(base.get("is_english")).astype("Int8")
            if "h1" in want:
                metrics["old_h1"] = metrics["content_hash"].map(base["h1"]).astype("Int8")
                old_h1 = "old_h1"
            print(f"[scan] joined base flags: {','.join(want[1:])}", flush=True)
    return metrics, old_h1


# --------------------------------------------------------------------------------------
# 模式 2：文件系统扫描（按 DSH 的发现规则：深度 1）
# --------------------------------------------------------------------------------------
def git_blob_sha(data: bytes) -> str:
    h = hashlib.sha1()
    h.update(b"blob %d\0" % len(data))
    h.update(data)
    return h.hexdigest()


def scan_fs(args, cfg: Cfg):
    import pandas as pd

    raw_roots = args.roots if isinstance(args.roots, (list, tuple)) else str(args.roots).split(",")
    roots = [os.path.abspath(os.path.expanduser(r.strip())) for r in raw_roots if r and r.strip()]
    print(f"[fs] roots={roots}", flush=True)
    cands = []
    for rank, root in enumerate(roots):
        if not os.path.isdir(root):
            print(f"[fs]   skip missing root: {root}", flush=True)
            continue
        try:
            entries = sorted(os.listdir(root))
        except OSError as e:
            print(f"[fs]   cannot list {root}: {e}", flush=True)
            continue
        for entry in entries:
            if entry == ".system":          # DSH 用户根会跳过 .system
                continue
            full = os.path.join(root, entry)
            if os.path.isdir(full):
                # 目录包内必须精确是 `SKILL.md`（与 Linux/CI 的大小写敏感语义一致；
                # 这里用目录项字符串比对，避免 Windows 文件系统大小写不敏感带来的误判）
                try:
                    sub_entries = set(os.listdir(full))
                except OSError:
                    continue
                if "SKILL.md" in sub_entries:
                    cands.append((rank, root, full, os.path.join(full, "SKILL.md"), "bundle"))
            elif entry.endswith(".md"):     # 平铺文件必须以小写 .md 结尾
                cands.append((rank, root, root, full, "flat"))
            # 嵌套目录、非 .md 文件：DSH 不会发现，这里也不报（保持与实现一致）

    rows = []
    seen_names = {}
    for rank, root, skill_dir, fpath, form in cands:
        try:
            with open(fpath, "rb") as fh:
                data = fh.read()
            content = data.decode("utf-8", errors="replace")
        except OSError as e:
            print(f"[fs]   read error {fpath}: {e}", flush=True)
            continue
        dir_name = os.path.basename(skill_dir) if form == "bundle" else ""
        rec = analyze_content(content, dir_name, os.path.basename(fpath), cfg)
        rec["content_hash"] = git_blob_sha(data)
        rec["location_class"] = "fs"
        rec["filename"] = os.path.basename(fpath)
        rec["dir_name"] = dir_name
        rec["root"] = root
        rec["rank"] = rank
        rec["form"] = form
        name = rec["name"]
        shadowed = 0
        if name:
            if name in seen_names:
                shadowed = 1
            else:
                seen_names[name] = (rank, fpath)
        rec["shadowed"] = shadowed
        rows.append(rec)
    if not rows:
        raise SystemExit("没有发现任何 skill（检查 --roots）")
    df = pd.DataFrame(rows)
    print(f"[fs] skills={len(df):,} shadowed={int(df['shadowed'].sum()):,}", flush=True)
    return df


# --------------------------------------------------------------------------------------
# 统计
# --------------------------------------------------------------------------------------
def _pct(a, b) -> float:
    return round(100.0 * a / b, 2) if b else 0.0


def _dist(s) -> dict:
    q = s.quantile([0.5, 0.9, 0.99]).to_dict()
    return {"median": int(q[0.5]), "p90": int(q[0.9]), "p99": int(q[0.99]), "max": int(s.max())}


def _scale_agg(g) -> dict:
    n = len(g)
    d = {
        "n": int(n),
        "z1_pct": _pct(int(g["z1"].sum()), n),
        "z2_pct": _pct(int(g["z2"].sum()), n),
        "h1_spec_pct": _pct(int(g["h1_spec"].sum()), n),
        "h2_spec_pct": _pct(int((g["h2_spec"] == 1).sum()), int((g["h2_spec"] >= 0).sum())),
        "h3_spec_pct": _pct(int((g["h3_spec"] == 1).sum()), int((g["h3_spec"] >= 0).sum())),
        "h1_dsh_pct": _pct(int(g["h1_dsh"].sum()), n),
        "h2_dsh_pct": _pct(int((g["h2_dsh"] == 1).sum()), int((g["h2_dsh"] >= 0).sum())),
        "h3_dsh_pct": _pct(int((g["h3_dsh"] == 1).sum()), int((g["h3_dsh"] >= 0).sum())),
    }
    return d


def aggregate(df, old_h1=None) -> dict:
    n = len(df)
    z1 = int(df["z1"].sum())
    z2 = int(df["z2"].sum())
    both = int(((df["z1"] == 1) & (df["z2"] == 1)).sum())
    only_z1 = int(((df["z1"] == 1) & (df["z2"] == 0)).sum())
    neither = int((df["z1"] == 0).sum())

    spec_reasons = Counter()
    for s in df["h1_spec_reasons"]:
        for k in (s or "").split("|"):
            if k:
                spec_reasons[k] += 1
    dsh_reasons = Counter()
    for s in df["h1_dsh_reasons"]:
        for k in (s or "").split("|"):
            if k:
                dsh_reasons[k] += 1

    h3_spec_keys = Counter()
    for s in df["h3_spec_keys"]:
        for k in (s or "").split(","):
            if k:
                h3_spec_keys[k] += 1
    h3_dsh_keys = Counter()
    for s in df["h3_dsh_keys"]:
        for k in (s or "").split(","):
            if k:
                h3_dsh_keys[k] += 1

    fm_ok = df["fm_ok"] == 1
    out = {
        "n": n,
        "z1": z1, "z1_pct": _pct(z1, n),
        "z2": z2, "z2_pct": _pct(z2, n),
        "cross": {
            "both_z1_z2": both,
            "z1_only": only_z1,
            "neither": neither,
        },
        "z1_full": int(df["z1_full"].sum()), "z1_full_pct": _pct(int(df["z1_full"].sum()), n),
        "z2_strict": int(df["z2_strict"].sum()), "z2_strict_pct": _pct(int(df["z2_strict"].sum()), n),
        "fm_ok": int(fm_ok.sum()), "fm_ok_pct": _pct(int(fm_ok.sum()), n),
        "h1_spec": int(df["h1_spec"].sum()), "h1_spec_pct": _pct(int(df["h1_spec"].sum()), n),
        "h2_spec": int((df["h2_spec"] == 1).sum()),
        "h2_spec_denom": int((df["h2_spec"] >= 0).sum()),
        "h2_spec_pct": _pct(int((df["h2_spec"] == 1).sum()), int((df["h2_spec"] >= 0).sum())),
        "h3_spec": int((df["h3_spec"] == 1).sum()),
        "h3_spec_denom": int((df["h3_spec"] >= 0).sum()),
        "h3_spec_pct": _pct(int((df["h3_spec"] == 1).sum()), int((df["h3_spec"] >= 0).sum())),
        "h1_dsh": int(df["h1_dsh"].sum()), "h1_dsh_pct": _pct(int(df["h1_dsh"].sum()), n),
        "h2_dsh": int((df["h2_dsh"] == 1).sum()),
        "h2_dsh_denom": int((df["h2_dsh"] >= 0).sum()),
        "h2_dsh_pct": _pct(int((df["h2_dsh"] == 1).sum()), int((df["h2_dsh"] >= 0).sum())),
        "h3_dsh": int((df["h3_dsh"] == 1).sum()),
        "h3_dsh_denom": int((df["h3_dsh"] >= 0).sum()),
        "h3_dsh_pct": _pct(int((df["h3_dsh"] == 1).sum()), int((df["h3_dsh"] >= 0).sum())),
        "h1_spec_reasons": dict(spec_reasons.most_common()),
        "h1_dsh_reasons": dict(dsh_reasons.most_common()),
        "h3_spec_keys_top": dict(h3_spec_keys.most_common(25)),
        "h3_dsh_keys_top": dict(h3_dsh_keys.most_common(25)),
        "desc_len": _dist(df["desc_len"]),
        "desc_norm_len": _dist(df["desc_norm_len"]),
        "desc_over_cap": int((df["desc_norm_len"] > 500).sum()),
        "desc_1025_1536": int(((df["desc_len"] > 1024) & (df["desc_len"] <= 1536)).sum()),
        "when_used": int((df["when_len"] > 0).sum()),
        "when_pct": _pct(int((df["when_len"] > 0).sum()), n),
        "legacy_key_rows": int((df["legacy_keys"].fillna("") != "").sum()),
        "invalid_invocation_rows": int(df["h1_dsh_reasons"].fillna("").str.contains("invalid_invocation", regex=False).sum()),
        "model_disabled_rows": int((df["invoke_model"] == 0).sum()),
        "user_disabled_rows": int((df["invoke_user"] == 0).sum()),
        "discovery_case_risk": int(df["discovery_case_risk"].sum()),
        "discovery_case_risk_among_z1": int(((df["z1"] == 1) & (df["discovery_case_risk"] == 1)).sum()),
        "name_dir_mismatch": int(df["h1_spec_reasons"].fillna("").str.contains("name_dir_mismatch", regex=False).sum()),
        "by_location_class": {},
        "by_english": {},
        "notes": [
            "unit: one row per distinct SKILL.md content (GitSkills artifacts, dedup_primary == 1)",
            "z1 = name kebab + description non-empty (DSH); z2 = z1 + name<=64 + description<=1024 (Claude)",
            "z1_full additionally requires valid invocation switches / no legacy camel keys (== 1 - H1_dsh)",
            "z2_strict additionally requires name == folder name (== 1 - H1_spec)",
            "H2/H3 sentinel -1 = cannot be computed (front matter unparseable, or H1_dsh = 1 for H2_dsh)",
            "lengths use JS UTF-16 code-unit semantics (js_len)",
            "dataset mode cannot evaluate install location, so H1_dsh omits not_discovered; "
            "filename-case risk is recorded separately as discovery_case_risk",
            "H1_spec / H3_spec 是「agentskills.io 规范 / 可上传 claude.ai、Skills API」口径，"
            "不等于 Claude Code 加载失败：Claude Code 本地加载不校验 name/description 必填、长度与字段白名单，"
            "规范校验发生在上传/打包阶段（超集字段会硬报错）",
        ],
    }

    for loc, g in df.groupby("location_class"):
        out["by_location_class"][str(loc)] = _scale_agg(g)

    if "is_english" in df.columns:
        for flag, label in ((1, "english"), (0, "non_english")):
            g = df[df["is_english"] == flag]
            if len(g):
                out["by_english"][label] = _scale_agg(g)
        # 语种分层的重要口径提醒：is_english 由文本检测得到，空/无 front matter 的行会被判 0，
        # 因此 non_english 桶里混入了大量“根本没写 description”的行，解释前应先按 fm_ok 过滤。
        bad = df["fm_ok"] == 0
        if bad.any():
            out["notes"].append(
                "by_english 警告：is_english 由文本检测得到，空文本会被判非英语，"
                f"{int(bad.sum()):,} 条 front matter 不可解析的行里有 "
                f"{int((bad & (df['is_english'] == 0)).sum()):,} 条落在 non_english 桶；"
                "比较语种差异时应先限定 fm_ok=1 或只看 English 子集。")

    if old_h1 is not None and old_h1 in df.columns:
        m = df["old_h1"].notna()
        if m.any():
            agree = int((df.loc[m, "h1_spec"] == df.loc[m, "old_h1"]).sum())
            out["agreement_with_old_base_h1_pct"] = _pct(agree, int(m.sum()))
            out["old_base_h1_pct"] = _pct(int(df.loc[m, "old_h1"].sum()), int(m.sum()))

    # 示例
    ex = []
    for sel, tag in (
        ((df["z1"] == 1) & (df["z2"] == 0), "z1=1,z2=0（DSH 可加载、Claude 不可）"),
        (df["z1"] == 0, "z1=0（DSH 也加载不了）"),
    ):
        sub = df[sel].head(5)
        for r in sub.itertuples(index=False):
            ex.append({
                "tag": tag,
                "name": r.name,
                "desc_len": int(r.desc_len),
                "h1_spec_reasons": r.h1_spec_reasons,
                "h1_dsh_reasons": r.h1_dsh_reasons,
            })
    out["examples"] = ex
    return out


# --------------------------------------------------------------------------------------
# 输出：parquet / csv / json
# --------------------------------------------------------------------------------------
def write_tables(df, outdir: str) -> dict:
    paths = {}
    full = os.path.join(outdir, "h_metrics_full.parquet")
    df.to_parquet(full, index=False)
    paths["h_metrics_full.parquet"] = full

    z = df[["content_hash", "z1", "z2"]]
    zp = os.path.join(outdir, "z1_z2_labels.parquet")
    z.to_parquet(zp, index=False)
    paths["z1_z2_labels.parquet"] = zp

    zc = os.path.join(outdir, "z1_z2_labels.csv")
    z.to_csv(zc, index=False, encoding="utf-8-sig")
    paths["z1_z2_labels.csv"] = zc
    return paths


# --------------------------------------------------------------------------------------
# 输出：Excel
# --------------------------------------------------------------------------------------
def _xlsx_writer(path):
    try:
        import xlsxwriter  # noqa: F401
        return "xlsxwriter"
    except Exception:
        return "openpyxl"


def write_excel(df, stats: dict, outdir: str, sample_df=None) -> str:
    path = os.path.join(outdir, "z1_z2_检测结果.xlsx")
    engine = _xlsx_writer(path)
    if engine == "xlsxwriter":
        _write_excel_xlsxwriter(df, stats, path, sample_df)
    else:
        _write_excel_openpyxl(df, stats, path, sample_df)
    return path


def _summary_rows(stats: dict):
    """summary 页内容：(kind, *cells)。kind ∈ h1/h2/kv/hdr/row/note"""
    n = stats["n"]
    rows = [
        ("h1", "SKILL.md 检测结果（Claude/开放规范版 + DeepSeek Harness 版）"),
        ("note", f"样本单位：每条不同的 SKILL.md 内容（GitSkills，去重后 1 行）｜n = {n:,}"),
        ("note", "本页 = 汇总；数据见 z1_z2_1 / z1_z2_2 两页（Excel 单表行数上限，故分页）。"),
        ("h2", "一、加载指示 z1 / z2（每行 0/1）"),
        ("hdr", "指标", "含义", "数量", "占比"),
        ("row", "z1=1", "name+description 满足 DSH 加载条件（kebab 名、description 非空，无长度上限）",
         stats["z1"], stats["z1_pct"]),
        ("row", "z2=1", "name+description 满足规范/Claude 上传口径（kebab 名≤64、description 1–1024）",
         stats["z2"], stats["z2_pct"]),
        ("row", "z1=1 & z2=1", "两边都能（DSH 可加载 + 规范可上传）", stats["cross"]["both_z1_z2"],
         _pct(stats["cross"]["both_z1_z2"], n)),
        ("row", "z1=1 & z2=0", "DSH 能、规范/上传口径不能（description>1024 或 name>64）",
         stats["cross"]["z1_only"], _pct(stats["cross"]["z1_only"], n)),
        ("row", "z1=0", "DSH 也加载不了（name/description 不合规）",
         stats["cross"]["neither"], _pct(stats["cross"]["neither"], n)),
        ("note", "注：z2=1 一定是 z1=1（规范条件 ⊂ DSH 条件）；因此没有 z1=0 & z2=1 的行。"),
        ("note", "注：z2 是「符合 agentskills.io 规范 / 可上传 claude.ai、Skills API」的口径；"
                 "Claude Code 本地加载不校验这些字段（文档：字段全可选、不认识的忽略、YAML 坏了也照加载），接近全量通过。"),
        ("note", f"z1_full（再加上调用开关合法、无废弃驼峰键）= {stats['z1_full']:,}（{stats['z1_full_pct']}%）"),
        ("note", f"z2_strict（再加上 name=目录名）= {stats['z2_strict']:,}（{stats['z2_strict_pct']}%）"),
        ("h2", "二、H 指标（0=无债，1=有债）"),
        ("hdr", "指标", "Claude/规范版", "DeepSeek Harness 版"),
        ("row", "H1 合规 / 发现与解析", f"{stats['h1_spec']:,}（{stats['h1_spec_pct']}%）",
         f"{stats['h1_dsh']:,}（{stats['h1_dsh_pct']}%）"),
        ("row", "H2 预算（>1536 / >500）", f"{stats['h2_spec']:,}（{stats['h2_spec_pct']}%）",
         f"{stats['h2_dsh']:,}（{stats['h2_dsh_pct']}%）"),
        ("row", "H3 字段/可移植", f"{stats['h3_spec']:,}（{stats['h3_spec_pct']}%）",
         f"{stats['h3_dsh']:,}（{stats['h3_dsh_pct']}%）"),
        ("note", "H2/H3 分母为可解析 front matter 的行数；DSH 的 H2 在 H1_dsh=1 时记为无法计算。"),
        ("h2", "三、H1 失败原因（可重叠）"),
        ("hdr", "Claude/规范版原因", "数量", "DeepSeek Harness 版原因", "数量"),
    ]
    sr_items = list(stats["h1_spec_reasons"].items())
    dr_items = list(stats["h1_dsh_reasons"].items())
    for i in range(max(len(sr_items), len(dr_items))):
        a = sr_items[i] if i < len(sr_items) else ("", "")
        b = dr_items[i] if i < len(dr_items) else ("", "")
        rows.append(("row", a[0], a[1], b[0], b[1]))
    rows += [
        ("h2", "四、长度分布（字符数，JS UTF-16 口径）"),
        ("hdr", "指标", "median", "p90", "p99", "max"),
        ("row", "description", stats["desc_len"]["median"], stats["desc_len"]["p90"],
         stats["desc_len"]["p99"], stats["desc_len"]["max"]),
        ("row", "description 归一化后", stats["desc_norm_len"]["median"], stats["desc_norm_len"]["p90"],
         stats["desc_norm_len"]["p99"], stats["desc_norm_len"]["max"]),
        ("note", f"description 归一化后 >500（DSH 截断）= {stats['desc_over_cap']:,}；"
                 f"description >1024（规范违规）= {stats['h1_spec_reasons'].get('description_over_1024', 0):,}，"
                 f"其中 1025–1536 段 {stats['desc_1025_1536']:,}"),
        ("note", f"使用 when_to_use 的 skill = {stats['when_used']:,}（{stats['when_pct']}%）"),
        ("h2", "五、调用开关与发现层补充"),
        ("hdr", "项目", "数量"),
        ("row", "废弃驼峰键行数", stats["legacy_key_rows"]),
        ("row", "开关值非法行数", stats["invalid_invocation_rows"]),
        ("row", "disable-model-invocation: true 行数", stats["model_disabled_rows"]),
        ("row", "user-invocable: false 行数", stats["user_disabled_rows"]),
        ("row", "文件名大小写不是 SKILL.md 的行数", stats["discovery_case_risk"]),
        ("row", "其中 z1=1（DSH 能加载但发现层有风险）", stats["discovery_case_risk_among_z1"]),
        ("row", "name ≠ 目录名 行数", stats["name_dir_mismatch"]),
        ("h2", "六、H3 违规字段 Top（Claude/规范版）"),
        ("hdr", "字段", "出现次数"),
    ]
    for k, v in list(stats["h3_spec_keys_top"].items())[:12]:
        rows.append(("row", k, v))
    rows.append(("h2", "七、H3 违规字段 Top（DeepSeek Harness 版，DSH 会忽略的字段）"))
    rows.append(("hdr", "字段", "出现次数"))
    for k, v in list(stats["h3_dsh_keys_top"].items())[:12]:
        rows.append(("row", k, v))
    if stats["by_english"]:
        rows.append(("h2", "八、按语种"))
        rows.append(("hdr", "子集", "n", "z1%", "z2%", "H1_spec%", "H2_spec%", "H3_spec%",
                     "H1_dsh%", "H2_dsh%", "H3_dsh%"))
        for label, g in stats["by_english"].items():
            rows.append(("row", label, g["n"], g["z1_pct"], g["z2_pct"], g["h1_spec_pct"],
                         g["h2_spec_pct"], g["h3_spec_pct"], g["h1_dsh_pct"], g["h2_dsh_pct"],
                         g["h3_dsh_pct"]))
    rows.append(("h2", "九、按存放位置"))
    rows.append(("hdr", "location_class", "n", "z1%", "z2%", "H1_spec%", "H2_spec%", "H3_spec%",
                 "H1_dsh%", "H2_dsh%", "H3_dsh%"))
    for label, g in stats["by_location_class"].items():
        rows.append(("row", label, g["n"], g["z1_pct"], g["z2_pct"], g["h1_spec_pct"],
                     g["h2_spec_pct"], g["h3_spec_pct"], g["h1_dsh_pct"], g["h2_dsh_pct"],
                     g["h3_dsh_pct"]))
    if stats["examples"]:
        rows.append(("h2", "十、示例"))
        rows.append(("hdr", "类别", "name", "desc_len", "H1_spec 原因", "H1_dsh 原因"))
        for e in stats["examples"]:
            rows.append(("row", e["tag"], e["name"], e["desc_len"],
                         e["h1_spec_reasons"], e["h1_dsh_reasons"]))
    rows.append(("h2", "口径说明"))
    for note in stats["notes"]:
        rows.append(("note", "· " + note))
    return rows


def _write_summary_xlsxwriter(ws, stats, fmt):
    rows = _summary_rows(stats)
    for i, r in enumerate(rows):
        kind, cells = r[0], r[1:]
        if kind in ("h1", "h2"):
            ws.write(i, 0, cells[0], fmt["section"])
        elif kind == "hdr":
            for j, v in enumerate(cells):
                ws.write(i, j, v, fmt["hdr"])
        elif kind == "note":
            ws.write(i, 0, cells[0], fmt["note"])
        else:
            for j, v in enumerate(cells):
                if isinstance(v, (int, float)):
                    ws.write_number(i, j, v)
                else:
                    ws.write(i, j, v)
    ws.set_column(0, 0, 34)
    ws.set_column(1, 1, 44)
    ws.set_column(2, 2, 86)
    ws.set_column(3, 3, 14)
    ws.set_column(4, 4, 12)
    ws.set_column(5, 14, 14)
    return len(rows)


def _write_excel_xlsxwriter(df, stats: dict, path: str, sample_df=None):
    import xlsxwriter

    wb = xlsxwriter.Workbook(path, {"constant_memory": True, "strings_to_numbers": False})
    fmt = {
        "section": wb.add_format({"bold": True, "font_size": 12, "font_color": "#1F4E79"}),
        "hdr": wb.add_format({"bold": True, "bg_color": "#DCE6F1", "border": 1}),
        "note": wb.add_format({"italic": True, "font_color": "#595959"}),
    }

    ws = wb.add_worksheet("summary")
    _write_summary_xlsxwriter(ws, stats, fmt)

    n = len(df)
    n_sheets = max(1, (n + EXCEL_MAX_DATA_ROWS - 1) // EXCEL_MAX_DATA_ROWS)
    hashes = df["content_hash"].tolist()
    z1 = df["z1"].tolist()
    z2 = df["z2"].tolist()
    for si in range(n_sheets):
        start = si * EXCEL_MAX_DATA_ROWS
        end = min(n, start + EXCEL_MAX_DATA_ROWS)
        ws = wb.add_worksheet(f"z1_z2_{si + 1}")
        ws.write_row(0, 0, ["content_hash", "z1", "z2"], fmt["hdr"])
        ws.freeze_panes(1, 0)
        ws.set_column(0, 0, 42)
        ws.set_column(1, 2, 6)
        row = 1
        for i in range(start, end):
            ws.write_string(row, 0, hashes[i])
            ws.write_number(row, 1, int(z1[i]))
            ws.write_number(row, 2, int(z2[i]))
            row += 1
        print(f"[xlsx] sheet z1_z2_{si + 1}: {end - start:,} rows", flush=True)

    if sample_df is not None and len(sample_df):
        ws = wb.add_worksheet("样例400")
        cols = list(sample_df.columns)
        ws.write_row(0, 0, cols, fmt["hdr"])
        ws.freeze_panes(1, 0)
        ws.set_column(0, 0, 42)
        ws.set_column(1, len(cols) - 1, 12)
        for i, r in enumerate(sample_df.itertuples(index=False), start=1):
            for j, v in enumerate(r):
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    if isinstance(v, float) and math.isnan(v):
                        ws.write_blank(i, j, None)
                    else:
                        ws.write_number(i, j, v)
                else:
                    ws.write(i, j, "" if v is None else v)
        print(f"[xlsx] sheet 样例400: {len(sample_df):,} rows", flush=True)

    wb.close()


def _write_excel_openpyxl(df, stats: dict, path: str, sample_df=None):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    wb = Workbook(write_only=True)
    ws = wb.create_sheet("summary")
    for r in _summary_rows(stats):
        kind, cells = r[0], list(r[1:])
        if kind in ("h1", "h2"):
            ws.append([cells[0]])
        elif kind == "hdr":
            ws.append(cells)
        elif kind == "note":
            ws.append([cells[0]])
        else:
            ws.append(cells)
    n = len(df)
    n_sheets = max(1, (n + EXCEL_MAX_DATA_ROWS - 1) // EXCEL_MAX_DATA_ROWS)
    hashes = df["content_hash"].tolist()
    z1 = df["z1"].tolist()
    z2 = df["z2"].tolist()
    for si in range(n_sheets):
        start = si * EXCEL_MAX_DATA_ROWS
        end = min(n, start + EXCEL_MAX_DATA_ROWS)
        ws = wb.create_sheet(f"z1_z2_{si + 1}")
        ws.append(["content_hash", "z1", "z2"])
        for i in range(start, end):
            ws.append([hashes[i], int(z1[i]), int(z2[i])])
    if sample_df is not None and len(sample_df):
        ws = wb.create_sheet("样例400")
        ws.append(list(sample_df.columns))
        for r in sample_df.itertuples(index=False):
            ws.append([None if (isinstance(v, float) and math.isnan(v))
                       else (int(v) if isinstance(v, bool) else v) for v in r])
    wb.save(path)


# --------------------------------------------------------------------------------------
# 输出：报告
# --------------------------------------------------------------------------------------
def write_report(stats: dict, outdir: str) -> str:
    n = stats["n"]
    lines = [
        "# SKILL.md 检测报告（两份检查清单 + z1/z2）",
        "",
        f"- 样本单位：每条不同的 SKILL.md 内容（GitSkills artifacts，`dedup_primary == 1`），**n = {n:,}**",
        "- 检测口径：Claude/开放规范版（`H指标检查清单.md`）+ DeepSeek Harness 版（`H指标检查清单_DSH版.md`）",
        "- 长度口径：JS UTF-16 code unit（`js_len`）；DSH 的 description 先做空白归一化再比上限",
        "",
        "## 1. 加载指示 z1 / z2",
        "",
        "| 指标 | 含义 | 数量 | 占比 |",
        "|---|---|---|---|",
        f"| z1=1 | name+description 满足 DSH 加载条件 | {stats['z1']:,} | {stats['z1_pct']}% |",
        f"| z2=1 | name+description 满足规范/Claude 上传口径 | {stats['z2']:,} | {stats['z2_pct']}% |",
        f"| z1=1 & z2=1 | 两边都能（DSH 可加载 + 规范可上传） | {stats['cross']['both_z1_z2']:,} | "
        f"{_pct(stats['cross']['both_z1_z2'], n)}% |",
        f"| z1=1 & z2=0 | DSH 能、规范/上传口径不能 | {stats['cross']['z1_only']:,} | "
        f"{_pct(stats['cross']['z1_only'], n)}% |",
        f"| z1=0 | DSH 也加载不了 | {stats['cross']['neither']:,} | "
        f"{_pct(stats['cross']['neither'], n)}% |",
        f"| z1_full | 再加调用开关合法、无废弃驼峰键 | {stats['z1_full']:,} | {stats['z1_full_pct']}% |",
        f"| z2_strict | 再加 name=目录名 | {stats['z2_strict']:,} | {stats['z2_strict_pct']}% |",
        "",
        "> z2=1 必然 z1=1（规范条件 ⊂ DSH 条件），因此不存在 z1=0 & z2=1 的行。",
        ">",
        "> **z2 的口径**：它是「符合 agentskills.io 规范 / 可上传 claude.ai、Skills API」的条件；"
        "Claude Code **本地加载**并不校验这些字段（官方文档：字段全可选、不认识的字段静默忽略、"
        "YAML 解析失败也照加载），所以 Claude Code 本地加载接近全量通过。规范校验发生在分发（上传/打包）阶段。",
        "",
        "## 2. H 指标",
        "",
        "| 指标 | Claude/规范版 | DeepSeek Harness 版 |",
        "|---|---|---|",
        f"| H1 合规 / 发现与解析 | {stats['h1_spec']:,}（{stats['h1_spec_pct']}%） | "
        f"{stats['h1_dsh']:,}（{stats['h1_dsh_pct']}%） |",
        f"| H2 预算（>1536 / >500） | {stats['h2_spec']:,}（{stats['h2_spec_pct']}%） | "
        f"{stats['h2_dsh']:,}（{stats['h2_dsh_pct']}%） |",
        f"| H3 字段/可移植 | {stats['h3_spec']:,}（{stats['h3_spec_pct']}%） | "
        f"{stats['h3_dsh']:,}（{stats['h3_dsh_pct']}%） |",
        "",
        f"H2/H3 分母：spec 为 front matter 可解析行 {stats['h2_spec_denom']:,}；"
        f"DSH 的 H2 分母为 H1_dsh=0 的 {stats['h2_dsh_denom']:,}",
        "",
        "## 3. H1 失败原因（可重叠）",
        "",
        "| Claude/规范版原因 | 数量 | DeepSeek Harness 版原因 | 数量 |",
        "|---|---|---|---|",
    ]
    sr = list(stats["h1_spec_reasons"].items())
    dr = list(stats["h1_dsh_reasons"].items())

    def _pair_cells(x, y):
        return "| {} | {} | {} | {} |".format(
            x[0] or "", f"{x[1]:,}" if x[0] else "",
            y[0] or "", f"{y[1]:,}" if y[0] else "")

    for i in range(max(len(sr), len(dr))):
        a = sr[i] if i < len(sr) else ("", 0)
        b = dr[i] if i < len(dr) else ("", 0)
        lines.append(_pair_cells(a, b))
    lines += [
        "",
        "## 4. description 长度",
        "",
        "| 指标 | median | p90 | p99 | max |",
        "|---|---|---|---|---|",
        f"| description | {stats['desc_len']['median']} | {stats['desc_len']['p90']} | "
        f"{stats['desc_len']['p99']} | {stats['desc_len']['max']} |",
        f"| description 归一化后 | {stats['desc_norm_len']['median']} | {stats['desc_norm_len']['p90']} | "
        f"{stats['desc_norm_len']['p99']} | {stats['desc_norm_len']['max']} |",
        "",
        f"- description 归一化后 >500（DSH 会截断）：**{stats['desc_over_cap']:,}**",
        f"- description >1024（规范违规）：**{stats['h1_spec_reasons'].get('description_over_1024', 0):,}**，"
        f"其中 1025–1536（违规但 Claude 未截断）{stats['desc_1025_1536']:,}",
        f"- 使用 `when_to_use` 的 skill：**{stats['when_used']:,}**（{stats['when_pct']}%）",
        "",
        "## 5. 调用开关 / 发现层补充",
        "",
        "| 项目 | 数量 |",
        "|---|---|",
        f"| 废弃驼峰键行数 | {stats['legacy_key_rows']:,} |",
        f"| 开关值非法行数 | {stats['invalid_invocation_rows']:,} |",
        f"| `disable-model-invocation: true` | {stats['model_disabled_rows']:,} |",
        f"| `user-invocable: false` | {stats['user_disabled_rows']:,} |",
        f"| 文件名大小写不是 `SKILL.md` | {stats['discovery_case_risk']:,} |",
        f"| 其中 z1=1（发现层有风险） | {stats['discovery_case_risk_among_z1']:,} |",
        f"| name ≠ 目录名 | {stats['name_dir_mismatch']:,} |",
        "",
        "## 6. H3 违规字段 Top",
        "",
        "| Claude/规范版字段 | 次数 | DeepSeek Harness 版（会被忽略） | 次数 |",
        "|---|---|---|---|",
    ]
    a = list(stats["h3_spec_keys_top"].items())[:15]
    b = list(stats["h3_dsh_keys_top"].items())[:15]
    for i in range(max(len(a), len(b))):
        x = a[i] if i < len(a) else ("", 0)
        y = b[i] if i < len(b) else ("", 0)
        lines.append(_pair_cells(x, y))
    if stats["by_english"]:
        lines += ["", "## 7. 按语种", "",
                  "| 子集 | n | z1% | z2% | H1_spec% | H2_spec% | H3_spec% | H1_dsh% | H2_dsh% | H3_dsh% |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for label, g in stats["by_english"].items():
            lines.append(
                f"| {label} | {g['n']:,} | {g['z1_pct']} | {g['z2_pct']} | {g['h1_spec_pct']} | "
                f"{g['h2_spec_pct']} | {g['h3_spec_pct']} | {g['h1_dsh_pct']} | {g['h2_dsh_pct']} | "
                f"{g['h3_dsh_pct']} |")
    lines += ["", "## 8. 按存放位置", "",
              "| location_class | n | z1% | z2% | H1_spec% | H2_spec% | H3_spec% | H1_dsh% | H2_dsh% | H3_dsh% |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for label, g in stats["by_location_class"].items():
        lines.append(
            f"| {label} | {g['n']:,} | {g['z1_pct']} | {g['z2_pct']} | {g['h1_spec_pct']} | "
            f"{g['h2_spec_pct']} | {g['h3_spec_pct']} | {g['h1_dsh_pct']} | {g['h2_dsh_pct']} | "
            f"{g['h3_dsh_pct']} |")
    if stats.get("agreement_with_old_base_h1_pct") is not None:
        lines += ["", "## 9. 与旧 skill_base 的对照", "",
                  f"- 旧 `skill_base` 的 H1 违规率：{stats.get('old_base_h1_pct')}%",
                  f"- 新旧 H1 判定一致率：{stats['agreement_with_old_base_h1_pct']}%",
                  "- 差异来自数据集自带 `name`/`description` 列与本脚本重新解析 front matter 的口径差异"
                  "（旧结果用数据集列，本脚本按 harness 实际解析方式重扫）。"]
    lines += ["", "## 说明", ""]
    for note in stats["notes"]:
        lines.append(f"- {note}")
    lines.append("")
    p = os.path.join(outdir, "z1_z2_report.md")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return p


# --------------------------------------------------------------------------------------
# 自检
# --------------------------------------------------------------------------------------
def selftest() -> int:
    cfg = Cfg()
    fails = []

    def fm_doc(pairs: str) -> str:
        return "---\n" + pairs + "\n---\n\n# body\n"

    cases = []

    def add(tag, content, dir_name, filename, exp):
        cases.append((tag, content, dir_name, filename, exp))

    add("valid", fm_doc("name: pdf-tools\ndescription: Extract text from PDFs."),
        "pdf-tools", "SKILL.md",
        dict(h1_spec=0, h2_spec=0, h3_spec=0, h1_dsh=0, h2_dsh=0, h3_dsh=0,
             z1=1, z2=1, z1_full=1, z2_strict=1))
    add("desc_1025", fm_doc("name: a\ndescription: " + "x" * 1025),
        "a", "SKILL.md",
        dict(h1_spec=1, z1=1, z2=0, h2_spec=0))
    add("name_upper", fm_doc("name: Foo\ndescription: d"),
        "Foo", "SKILL.md", dict(z1=0, z2=0, h1_spec=1, h1_dsh=1))
    add("name_65", fm_doc("name: " + "-".join(["a"] * 33) + "\ndescription: d"),
        "-".join(["a"] * 33), "SKILL.md",
        dict(z1=1, z2=0, h1_spec=1, h1_dsh=0))
    add("name_dir_mismatch", fm_doc("name: bar\ndescription: d"),
        "foo", "SKILL.md", dict(h1_spec=1, z2=1, z2_strict=0))
    add("no_frontmatter", "# just markdown\n", "x", "SKILL.md",
        dict(h1_spec=1, h1_dsh=1, z1=0, z2=0, h2_spec=-1, h3_spec=-1, h2_dsh=-1))
    add("when_to_use", fm_doc("name: a\ndescription: d\nwhen_to_use: " + "y" * 1600),
        "a", "SKILL.md", dict(h3_spec=1, h3_dsh=1, h2_spec=1, z1=1, z2=1))
    add("whenToUse_camel", fm_doc("name: a\ndescription: d\nwhenToUse: trigger"),
        "a", "SKILL.md", dict(h3_spec=1, h3_dsh=0, h2_spec=0, z1=1))
    add("desc_600", fm_doc("name: a\ndescription: " + "z" * 600),
        "a", "SKILL.md", dict(h2_dsh=1, h2_spec=0, h1_dsh=0, z1=1, z2=1))
    add("inv_invalid", fm_doc("name: a\ndescription: d\ndisable-model-invocation: maybe"),
        "a", "SKILL.md", dict(h1_dsh=1, z1=1, z1_full=0, h2_dsh=-1))
    add("legacy_key", fm_doc("name: a\ndescription: d\ndisableModelInvocation: true"),
        "a", "SKILL.md", dict(h1_dsh=1, z1=1, z1_full=0))
    add("inv_yes_no", fm_doc("name: a\ndescription: d\nuser-invocable: NO"),
        "a", "SKILL.md", dict(h1_dsh=0, z1_full=1, invoke_user=0))
    add("bom", "\ufeff---\nname: a\ndescription: d\n---\n", "a", "SKILL.md",
        dict(h1_spec=1, z1=0))
    add("name_int", fm_doc("name: 123\ndescription: d"),
        "123", "SKILL.md", dict(z1=0, h1_spec=1))
    add("desc_newline", fm_doc("name: a\ndescription: >-\n  multi\n  line " + "k" * 980),
        "a", "SKILL.md", dict(z1=1))

    for tag, content, dir_name, filename, exp in cases:
        got = analyze_content(content, dir_name, filename, cfg)
        for k, v in exp.items():
            g = got.get(k)
            if g != v:
                fails.append(f"{tag}: {k} expected {v!r} got {g!r}")

    # fs 模式发现规则
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        def put(rel, body):
            p = os.path.join(td, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(body)
        put("good/SKILL.md", fm_doc("name: good\ndescription: d"))
        put("lower/skill.md", fm_doc("name: lower\ndescription: d"))
        put("flat.md", fm_doc("name: flat\ndescription: d"))
        put("deep/sub/SKILL.md", fm_doc("name: deep\ndescription: d"))
        put(".system/x/SKILL.md", fm_doc("name: sys\ndescription: d"))
        args = argparse.Namespace(roots=td)
        df = scan_fs(args, cfg)
        names = set(df["name"])
        for expect in ("good", "flat"):
            if expect not in names:
                fails.append(f"fs: expected {expect} discovered; got {sorted(names)}")
        for not_expect in ("lower", "deep", "sys"):
            if not_expect in names:
                fails.append(f"fs: {not_expect} should NOT be discovered")

    if fails:
        print("SELFTEST FAILED")
        for f in fails:
            print(" -", f)
        return 1
    print(f"SELFTEST OK ({len(cases)} front-matter cases + fs discovery)")
    return 0


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SKILL.md 接口债检测（Claude/开放规范版 + DeepSeek Harness 版）")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("dataset", help="扫描 GitSkills artifacts parquet")
    d.add_argument("--artifacts", default=r"D:\datasets\gitskills\data\artifacts")
    d.add_argument("--base", default="rq1/skill_base_v5.parquet",
                   help="可选：旧 skill_base，用于并入 is_english 并做一致性对照")
    d.add_argument("--out", default=".")
    d.add_argument("--catalog-cap", type=int, default=500)
    d.add_argument("--when-budget", type=int, default=1536)
    d.add_argument("--desc-max", type=int, default=1024)
    d.add_argument("--name-max", type=int, default=64)
    d.add_argument("--max-parts", type=int, default=0)
    d.add_argument("--max-rows", type=int, default=0)
    d.add_argument("--jobs", type=int, default=1, help="并行扫描的进程数（默认 1）")
    d.add_argument("--no-excel", action="store_true")

    f = sub.add_parser("fs", help="按 DSH 发现规则扫描真实目录")
    f.add_argument("--roots", required=True, help="逗号分隔的 skill 根目录（按发现优先级排序）")
    f.add_argument("--out", default=".")
    f.add_argument("--catalog-cap", type=int, default=500)
    f.add_argument("--when-budget", type=int, default=1536)

    sub.add_parser("selftest", help="运行内置自检")

    r = sub.add_parser("report", help="从已有 h_metrics_full.parquet 重新生成统计/报告/Excel")
    r.add_argument("--metrics", default="h_metrics_full.parquet")
    r.add_argument("--out", default=".")
    r.add_argument("--no-excel", action="store_true")
    return p


def finish_dataset(df, old_h1, args, do_write_tables: bool = True) -> None:
    """统计 + 写表 + 写 Excel + 写报告（dataset / report 两个子命令共用）。"""
    stats = aggregate(df, old_h1)
    paths = write_tables(df, args.out) if do_write_tables else {}

    sample_df = None
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sample_path = next((p for p in (
        os.path.join(args.out, "sample_400_en_v2.csv"),
        os.path.join(script_dir, "sample_400_en_v2.csv")) if os.path.exists(p)), None)
    if sample_path:
        try:
            import pandas as pd
            smp = pd.read_csv(sample_path)
            if "content_hash" in smp.columns:
                cols = ["content_hash", "z1", "z2", "h1_spec", "h2_spec", "h3_spec",
                        "h1_dsh", "h2_dsh", "h3_dsh"]
                sample_df = smp[["content_hash"]].merge(df[cols], on="content_hash", how="left")
        except Exception as e:
            print(f"[warn] sample join failed: {e}", flush=True)

    if not args.no_excel:
        paths["z1_z2_检测结果.xlsx"] = write_excel(df, stats, args.out, sample_df)
    paths["z1_z2_report.md"] = write_report(stats, args.out)
    paths["z1_z2_summary.json"] = os.path.join(args.out, "z1_z2_summary.json")
    with open(paths["z1_z2_summary.json"], "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    print(json.dumps({k: stats[k] for k in
                      ["n", "z1", "z1_pct", "z2", "z2_pct", "z1_full", "z2_strict",
                       "h1_spec_pct", "h2_spec_pct", "h3_spec_pct",
                       "h1_dsh_pct", "h2_dsh_pct", "h3_dsh_pct"]},
                     ensure_ascii=False, indent=2), flush=True)
    for k, v in paths.items():
        print(f"[out] {k}: {v}", flush=True)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "selftest":
        return selftest()

    cfg = Cfg(catalog_cap=getattr(args, "catalog_cap", 500),
              when_budget=getattr(args, "when_budget", 1536),
              desc_max=getattr(args, "desc_max", 1024),
              name_max=getattr(args, "name_max", 64))
    os.makedirs(args.out, exist_ok=True)

    if args.cmd == "report":
        import pandas as pd
        df = pd.read_parquet(args.metrics)
        old_h1 = "old_h1" if "old_h1" in df.columns else None
        finish_dataset(df, old_h1, args, do_write_tables=False)
        return 0

    if args.cmd == "dataset":
        df, old_h1 = scan_dataset(args, cfg)
        finish_dataset(df, old_h1, args)
        return 0

    if args.cmd == "fs":
        df = scan_fs(args, cfg)
        csv_path = os.path.join(args.out, "fs_metrics.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"[out] fs_metrics.csv: {csv_path} rows={len(df):,}", flush=True)
        lead = df[df["shadowed"] == 0]
        print(f"[fs] winner skills={len(lead):,} z1={int(lead['z1'].sum()):,} "
              f"z2={int(lead['z2'].sum()):,} H1_dsh_debt={int(lead['h1_dsh'].sum()):,}", flush=True)
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
