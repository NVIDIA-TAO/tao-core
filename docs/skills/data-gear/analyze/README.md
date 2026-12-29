# analyze: find where the kept checkpoint fails

## What it does and why

The analyze step turns the kept checkpoint's proxy evaluation into a gap report: ranked failure groups,
each with its failure kind, its slice (for PAS, an `attribute=value` group), the samples affected and the
query samples to search from. Mining and generation work only on what this report names, so a wrong or
noisy report wastes the whole round. It loads no model: it reads saved measurements
(`khai/core/cv/workflows/steps/data_gear.yaml`).

## When it runs

First step of every round. It reads `@best.eval`, so it always analyses the best model so far: the baseline
in round 1, then whatever keep_best kept. It does not score the proxy set again. In a gap-analysis-only
plan it runs once, after the baseline evaluation (`final: [analyze]`, `khai/harness/cv/planner/compose.py`).

## Inputs and outputs

- Input: `evaluation` (`@best.eval`, an evaluate step or a keep_best step).
- Output: `failures` and `sample_count` (`gap_report.json`). With `astra_attribute`, also a root-cause
  ledger (`root_cause_ledger.json`, schema `khai.root-cause-ledger.v1`): one entry per cause (`RC-nn`) with
  its failure group, status (`open`, `fixed`, `review`) and a suggestion (`mine` or `generate`). KHAI prints
  it each round as `root_cause_report_round_<nn>.md` (`khai/harness/cv/loop/root_cause_report.py`).

Failure kinds of `embedding.retrieval.v1`: `retrieval.miss_at_1`, `retrieval.low_ap` (the task analyzer's;
option `minimum_ap: 0.5`), `attribute.violation` (`astra_attribute`), `attribute.confusion`
(`deterministic_v2`) (`khai/core/cv/catalog/tasks/embedding/retrieval.yaml`).

## The methods

| Method | What it finds | Model or VLM |
| --- | --- | --- |
| `task_metrics` (shipped default) | the task analyzer's failure kinds and slices | none |
| `astra_attribute` (`siglip2-pas` catalog method) | attribute groups whose queries' top-1 image lacks the asked `attribute=value`, ranked by impact, confirmed by a VLM on sampled failures so metadata noise does not rank as a failure | VLM (the DEFT profile, `/model deft vlm`) |
| `deterministic_v2` | the lowest-AP queries per dataset and difficulty, each with the attribute confusion its ranking shows | none; must be paired with `deterministic_v2` mining |

## Procedure

1. Write `{"id": "gap", "op": "analyze", "in": {"evaluation": "@best.eval"}}` as the round's first step.
2. Leave out `method` unless a plan command asks for another one.
3. Read the digest's analyze line (`failures`, `sample_count`) and, for Astra, the router line that follows
   from its advice.

In a DEFT round (a segment with `round`), an Astra analysis also receives the router's history as
`options`: `round`, `pool_used` (trained rows over the pool's rows) and `previous_ledger` (the last round's
ledger), so the ledger carries causes across rounds (`khai/harness/cv/segments.py`).

## Settings that change it (params, `khai/core/cv/schema/methods/gap_analysis.py`, defaults in `defaults.py`)

- `task_metrics`: `minimum_support` (1), `hardness_threshold` (0.0).
- `astra_attribute`: `selection` (`budget`: rank by excess violations and fill `target_rows`; `topk`: the
  `weak_group_count` highest violation rates), `minimum_support` (20), `weak_group_count` (4),
  `target_rows` (4096), `rows_per_group` (256), `candidate_groups` (30), `samples_per_group` (20),
  `min_confirm` (0.2), `prior_strength` (5.0), `attribute_prior_strength` (0.0),
  `max_groups_per_attribute` (0: no cap), `excluded_attributes` ([]), `verify` (true; false: metadata
  only, no VLM call), `max_calls` (800), `workers` (8), `model`, `base_url`, `api_key_env`,
  `max_output_tokens` (1024), `advice_max_output_tokens` (6000), `timeout_s` (180), `image_side` (512).
- `deterministic_v2`: `gap_fraction` (0.25), `max_gap_queries` (10000), `evidence_depth` (20).
- Plan `methods.gap_analysis`: `{name, params}`; params left out keep the defaults.

## What to check

- `failures` is not empty; a report with no failure group stops the segment before mining (`stopped early:
  no_proxy_failures`).
- The top groups are large enough to matter: compare each group's affected count with the proxy size. A
  group of 20 out of 5,000 queries cannot move `retrieval_map` much even when fully fixed.
- For Astra: the confirmation rates. A group with a low share of VLM-confirmed failures is likely label
  noise; `min_confirm` drops it under `budget` selection.
- Across rounds: a cause marked `fixed` stays fixed; an open cause whose rate does not fall after two
  rounds of mining needs another fix (generation, or more pool data).

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| session fails before any step: Astra endpoint check | the DEFT VLM endpoint is down or its key is wrong | fix the endpoint or key behind `/model deft vlm`, then resume the plan |
| `dataset`: PAS vocabulary missing | `vocab/` not beside the proxy folder | add `attribute_vocab.json`, `accessory_vocab.json` |
| report has only tiny groups | proxy too small for the slices | grow the proxy; or lower `minimum_support` by a plan command |
| the same groups every round, no gain | the pool has no samples like them | let the round generate for them, or add pool data |
| `deterministic_v2` mining refused | mining method paired with another gap analysis | choose both as `deterministic_v2` |
| analysis slow or VLM calls capped | `max_calls` or `timeout_s` reached | lower `candidate_groups` or `samples_per_group`; raise `workers` if the endpoint allows |

Background: [gap and failure analysis](../references/gap-analysis.md).
