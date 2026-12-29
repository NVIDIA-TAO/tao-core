# split: prepare the data roles

## What it does and why

A DEFT plan reads its data as named roles. Each role has one job, and the loop's numbers mean something
only when no sample, image or person is in two roles:

| Role | Job in the loop | Read by |
| --- | --- | --- |
| `proxy` | the validation set: the KPI of every evaluation, the gap analysis, keep-best | evaluate, analyze, keep_best |
| `mining_pool` | candidates to mine from (`real` and, optionally, `synthetic` sources) | mine, train |
| `benchmark` | the test set, sealed: scored once for the final report | the plan's final benchmark only |
| `training` | a ready training set (the `train` workflow, not the DEFT loop) | train |

Role names are from `khai/core/cv/vocab.py` (`Role`). Other names are accepted and normalized:
`validation`, `val`, `proxy_kpi` → `proxy`; `mining`, `pool` → `mining_pool`; `test` → `benchmark`;
`train` → `training`.

Splitting matters because the loop tunes on the proxy set every round: it mines near proxy failures and
keeps the checkpoint that scores best on the proxy set. If a proxy person or frame also sits in the pool,
mining copies the answer into training, and the proxy score rises without the model getting better.

## When it runs

Before the request. **KHAI does not split a dataset for you: a split step is not built yet.** The user (or
an agent with a code sandbox) prepares one folder per role; KHAI checks the result when it stages the data
(see [data](../data/README.md)).

## Inputs and outputs

- Input: the source data with its labels and any grouping keys (person identity, camera, video, capture
  session, source dataset).
- Output: one folder per role, each with `annotations.jsonl` and `images/`
  (`khai/core/cv/schema/packs.py`: `DATASET_MANIFEST_FILE`, `IMAGES_DIR`), and the request's `data` block:

```yaml
data:
  proxy: /data/pas/proxy
  mining_pool: {real: /data/pas/pool}
  benchmark: /data/pas/benchmark
```

For the `retrieval.identities` format (the `embedding.retrieval.v1` task, which `siglip2-pas` serves),
each row needs `sample_id`, `file_name` and `identity`, and may give `role` (`query`, `gallery` or `both`)
(`khai/core/cv/catalog/tasks/embedding/retrieval.yaml`).

## Procedure

1. Choose the grouping key that must not cross roles. For person re-identification it is the physical
   person, and for video data also the video, tracklet or capture session: consecutive frames are near
   duplicates. Check that identity labels are global, not local to one video or session.
2. Split by group, not by image. Assign whole groups to roles, so every image of one person lands in one
   role.
3. Size the proxy set so that its score is stable: enough queries per failure group you care about that
   one sample does not move the KPI by more than the gain you hope to measure. Give each attribute value
   the loop should improve enough queries; the gap analysis reports only groups of at least
   `minimum_support` samples (`astra_attribute` default 20).
4. Make the mining pool large and varied. Mining can only find what the pool holds; a pool that is a copy
   of the proxy distribution helps little, and one without the failing attribute values cannot fix them.
5. Seal the benchmark. Keep it out of every tuning decision, including your own inspection of failures.
6. Remove exact and near duplicates across roles (same file, re-encoded file, consecutive frames).
7. Check the folders with [`scripts/check_dataset_layout.py`](../scripts/README.md) before the request.

## Settings that change it

- `data` in the request: the folders, `{real: ..., synthetic: ...}` for a pool, and per dataset `uri`,
  `format`, `version`, `sealed`, `if_present` (`khai/core/cv/schema/request.py`, `Dataset`).
- `benchmark` is an optional role of `deft_mining` (`optional_roles: [benchmark]`); without it, the plan
  has no sealed final score.
- `planner.plan.reuse_identity` is `sample_id` in `khai/core/cv/defaults.py`: KHAI treats a sample as
  already used by its id.

## What to check

- No `sample_id` and no image content in two roles. KHAI's own staging check (`check_disjoint`) fails with
  `role_overlap` otherwise.
- No person identity in two roles (KHAI does not check this; check it yourself).
- Per role: row count, identities, rows per identity, and for PAS the share of each attribute value. A
  proxy group with a handful of rows will rank as a failure by noise.
- The proxy and benchmark distributions are alike; the pool covers the values the proxy fails on.

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| staging fails `role_overlap` | a sample id or an identical image is in two roles | remove it from one role; re-run the checker script |
| proxy KPI jumps after round 1, benchmark does not | leakage by person or by near-duplicate frames | re-split by identity and by video or session |
| gap analysis reports no failure group | proxy too small for `minimum_support` | grow the proxy set, or lower `minimum_support` in the plan's method params |
| mining finds nothing useful | the pool lacks the failing attribute values | add data to the pool, or let the round generate (see [generate](../generate/README.md)) |
| "Prepare it in the task's layout (annotations.jsonl and images/)" | a role folder is not in KHAI's layout | convert it; see [data](../data/README.md) |

Background: [dataset splits and leakage](../references/dataset-splits-and-leakage.md).
