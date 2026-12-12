# GitSkills / Agent Skills — MSR 2027 Mining Challenge replication package

This repository contains the code and summary data for the paper **“Interface Debt and Routing in Agent Skills: H/S Metrics, Description Length, and Scoring Rules”** (MSR 2027 Mining Challenge).

It covers four analyses:

1. **RQ1 conformance**: H1 (parsing/naming), H2 (description length), H3 (front-matter fields), S1/S2 labels, three-profile funnel, admission tiers.
2. **RQ2 routing**: 600 targets × four catalog types (repo/domain/random/crowded) × two render budgets, with target-hit and acceptable-set scoring, Jaccard, and GEE.
3. **Admission and front-matter taxonomy**: DSH vs upload admission (2×2), hard-failure reasons, and why 218,132 front matters are unparsable.
4. **Debt-severity routing**: 198 debt targets spanning D=1..5, four catalogs, strict vs resolved scoring.

## Data

The full dataset is **GitSkills**, July 2026 snapshot:

- Zenodo: <https://doi.org/10.5281/zenodo.21875637>
- Parquet mirror: <https://huggingface.co/datasets/mvaccargiu/gitskills>
- Paper: arXiv:2608.10906

The raw `artifacts` Parquet parts are **not** included (several GB). Download them and point the scripts at the directory containing `*.parquet` with at least:

```
file_sha, repo_full_name, path, filename, content
```

Small samples are in `data/samples/`:

- `sample_base.parquet` — 60 contents with name/description,
- `rq1_artifacts_sample.parquet` — matching `content` rows,
- `queries_sample.jsonl`, `catalogs_sample.jsonl`, `tasks_sample.jsonl`, `results_sample.jsonl` — one-row examples of the routing format.

Gold standard: `data/gold/gold_200_final_v2.xlsx` (200 items, two annotators + adjudication).

## Environment

Python 3.10+:

```bash
pip install -r requirements.txt
export DEEPSEEK_API_KEY=...          # only needed for query generation / routing / judging
```

The scripts were run on Windows with absolute paths under `gitskills_annotation/`. Before running elsewhere, replace the `W = r"D:\..."` / `HERE = r"D:\..."` constants with your local root, or run from a directory laid out as:

```
gitskills_annotation/
  task5_run/targets_600.csv
  task5_run/targets_meta.jsonl
  task6_inputs/candidate_pool.parquet
  task6_inputs/queries_frozen.jsonl
  three_way_subset.parquet
  h_metrics_full.parquet
  rq1/s12_full_labels.parquet
```

`code/rq1/compute_metrics.py` is the RQ1 entry point and can rebuild the metric parquet from the raw artifacts; the other RQ1 scripts are the individual metric definitions used by it.

## RQ1 — conformance metrics

```bash
python code/rq1/compute_metrics.py \
  --artifacts /path/to/artifacts \
  --out /tmp/rq1_out
```

It writes `h_metrics_full.parquet`, `rq1_metrics.parquet`, `three_way_subset.parquet`, and summary JSON/Markdown. Expected headline numbers (1,877,981 distinct contents):

| metric | value |
|---|---:|
| H1 fail | 474,090 (25.24%) |
| H2 missing | 230,034 (12.25%) |
| H3 extra field | 643,709 (38.78% of 1,659,849 parsable) |
| z1 (DSH loadable) | 1,536,933 (81.84%) |
| three-profile conformant | 879,640 (46.84%) |
| S1 / S2 | 44.37% / 2.86% |

`code/rq1/s12_rules.py`, `rq1_metrics.py`, `three_way_subset.py` are imported by `compute_metrics.py`.

## RQ2 — routing benchmark

The 600 targets and frozen queries are built once, then reused by all conditions.

1. **Targets/catalogs** (repo, domain, random10, crowded10): `code/rq2/rq2_final_prepare.py`.
2. **Larger k** (20/50/100/200): `code/rq2/rq2_final_sizes.py`.
3. **Routing**: `code/rq2/run_routing.py` (OpenAI-compatible API; default `deepseek-chat`).

```bash
python code/rq2/run_routing.py \
  --tasks data/samples/tasks_sample.jsonl \
  --out /tmp/routes.jsonl \
  --model deepseek-chat --key-env DEEPSEEK_API_KEY
```

4. **Analysis**: `rq2_final_table.py` (accuracy + Jaccard + CIs) and `rq2_final_jaccard.py`.
5. **Acceptable-set judge**: `code/rq2/judge600.py` and `clean500_judge.py`; `clean500_prepare.py` builds the 264-target ≤500 subset.
6. **Neutral-query control**: `neutral_queries.py`, `neutral_judge.py`, `neutral_analyze.py`.

Expected main results (deepseek-chat, 1,536 render):

| catalog | n | hit rate |
|---|---:|---:|
| repo | 600 | 95.8% |
| domain | 475 | 96.0% |
| random10 | 600 | 98.3% |
| crowded10 | 600 | 80.0% |
| random200 | 600 | 90.8% |
| crowded200 | 600 | 60.3% |

Full 12-condition table: `data/results/table_all.csv`.

## Admission and front-matter taxonomy

`code/admission/fm_invalid_taxonomy.py` samples 2,000 of the 218,132 unparsable contents and classifies them (no front matter / empty / YAML error / BOM / missing close). Expected: 59.6% no front matter, 18.0% empty, 18.0% YAML error, 3.0% BOM.

`code/admission/review_fixes_calc.py` recomputes the admission 2×2 and hard-failure breakdown:

- both profiles pass: 879,640 (46.84%),
- DSH pass / upload fail: 657,293 (35.00%),
- DSH fail: 341,048 (18.16%),
- field violations causing DSH failure: 266 (0.08%).

Reports: `data/results/admission_report.md`, `data/results/fm_invalid_report.md`.

## Debt-severity routing

`code/debt/` builds the 198-target set spanning D=1..5 (one point per failed H/S component), four catalogs with 9 competitors each, generates one query per target, and routes them.

- `debt_select.py` — sample 50 per score (D5 limited to 29 routable English skills),
- `debt_prepare.py` — parse body/description/repo and build catalogs,
- `debt_queries.py` — generate queries,
- `debt_tasks.py` — build routing tasks.

Expected: strict exact-match accuracy falls from 91.2% (D1) to 43.2% (D4), but after resolving answers to catalog entries D1–D5 are 89–95%; the drop is a name-format artifact. Report: `data/results/report.md`.

## Gold standard

`data/gold/gold_200_final_v2.xlsx` is the adjudicated 200-item S1/S2 gold set. `code/gold_ai_vs_rule_kappa.py` computes rule-vs-gold and AI-vs-rule agreement (Cohen's κ and F1). Expected: rule F1 0.854/0.903, κ 0.738/0.849; inter-annotator κ 0.769/0.886.

## File map

```
code/rq1/            metric definitions + compute_metrics.py
code/rq2/            catalog/query/routing/judge/analysis scripts
code/admission/      front-matter taxonomy + admission 2×2
code/debt/           debt-severity experiment
code/gold_ai_vs_rule_kappa.py
data/gold/           gold_200_final_v2.xlsx
data/samples/        small parquet/JSONL examples
data/results/        summary CSVs and reports
```

## Notes and limitations

- Paths are absolute in several scripts; they are research code, not a turnkey package.
- The LLM router/judge calls are not deterministic across API versions; freeze the model name and temperature as in the paper.
- Raw GitSkills contents are subject to the dataset license; this repository redistributes only small samples and aggregate results.
- For questions, contact the paper authors.
