# data: stage and check the plan's data

## What it does and why

Before any step of a plan runs, KHAI turns each data role into a content-addressed snapshot and checks the
plan against it. This catches a wrong folder, a wrong format, roles that share samples or a teacher that
cannot run the plan before a GPU hour is spent on training. Staging never opens data itself: every read is a
Job through the dataset services (`khai/harness/cv/runner/staging.py`).

## When it runs

- In a plan run in segments: inside the plan revision's **first segment** (normally `baseline`), before its
  first step. The result is saved as `<sessions>/staged/<plan>.<revision>.json` and later segments read it
  back. A failed check fails that segment with no step run and nothing saved, so the next first segment
  checks again (`khai/harness/cv/segment_session.py`, `spec`).
- In a plan run as gear stages: at the start of the Data Gear session. That workflow also has a
  `check_pool` step at the start of every round (`khai/core/cv/workflows/data_gear/deft_mining.yaml`).

## Inputs and outputs

- Inputs: the request's `data` block (every role, the sealed benchmark included), the data format of the
  teacher's task (`siglip2-pas`: `retrieval.identities`), the start checkpoint, the plan's ops and methods.
- Outputs: one snapshot reference per role, each role's profile, and the mining pool's row count
  (`pool_rows`, which the gap analysis uses for its `pool_used` share).

## Procedure (what KHAI does)

1. **Probe and snapshot** each role's location (`probe`, then `snapshot` Jobs). A role marked `if_present`
   whose location is not reachable is left out; that is allowed only for a role the workflow marks optional.
2. **check_disjoint**: one Job indexes every role snapshot in the data format and checks that no two roles
   share a sample or an image (by content digest). It fails with `dataset` (with the role's path) or
   `role_overlap` (`khai/harness/cv/runner/operations.py`).
3. **check_plan** (segments): the teacher's binding is current and fits the KPI's objective, the data format,
   the GPUs and a non-empty start checkpoint; the binding permits the plan's model operations
   (`unsupported_operation` otherwise); the model can mine when the plan mines; and when the gap analysis
   reads the PAS vocabulary (`astra_attribute`, `deterministic_v2`), its folder exists.
4. **Pool check** (gear stages only): `check_pool` counts pool samples not trained on yet and stops the loop
   when none are left (`no_data_left`). A plan run in segments has no such step: its mine steps skip every
   sample already trained on (`exclude: @trained`).

## Layout KHAI expects

```
<role folder>/
├── annotations.jsonl     one JSON row per sample
└── images/               every file the rows reference
```

For `retrieval.identities`, a row is `{"sample_id": "...", "file_name": "...", "identity": ..., "role":
"query|gallery|both"}`, with `role` optional (default `both`). The PAS vocabulary that Astra and
`deterministic_v2` read is the folder `vocab/` beside the proxy role's folder, holding `attribute_vocab.json`
and `accessory_vocab.json` (`vocab_dir` in `segment_session.py`, `check_vocab` in `staging.py`).

## Settings that change it

- Request `data`: role folders; `mining_pool` as `{real: ..., synthetic: ...}` (`PoolSource`); per dataset
  `uri`, `format`, `version`, `sealed`, `if_present`.
- Request `model.checkpoint`: the start checkpoint (`@start`).
- `planner.datasets.image_extensions` (the files a probe counts as images) and
  `planner.datasets.embedding_roles` (`proxy`, `mining_pool`: the roles whose embeddings mining compares) in
  `khai/core/cv/defaults.py`.
- The plan's gap analysis method: `astra_attribute` and `deterministic_v2` add the vocabulary check.

## What to check

- The first segment's digest is not `segment_failed ... no step ran`. If it is, the error names the role.
- Before the request: run [`../scripts/check_dataset_layout.py`](../scripts/README.md) on the role folders.
  It checks the layout, unique ids and overlap between roles; it does not replace `check_disjoint`.
- The proxy folder has its `vocab/` sibling when the plan uses Astra or `deterministic_v2`.

## Common failures

| Error | Cause | Fix |
| --- | --- | --- |
| `dataset`: "... could not be staged as a retrieval.identities dataset ... Prepare it in the task's layout (annotations.jsonl and images/)" | wrong folder or layout | point the role at a folder in the layout above |
| `role_overlap` | two roles share a sample id or an identical image | remove the overlap and re-request; every teacher would fail the same way, so `finish` with `exhausted` if the plan is running |
| `dataset`: "The Astra gap analysis reads the dataset's PAS vocabulary at ..." | `vocab/` missing beside the proxy folder | add `attribute_vocab.json` and `accessory_vocab.json` there |
| `unsupported_operation` | the teacher's binding does not permit an op the plan uses | choose a teacher that lists the op (`siglip2-pas` lists `mine` and `analyze`) |
| `invalid_checkpoint` or a checkpoint sha256 error | the teacher's start checkpoint is missing or corrupt | this teacher is done; the next teacher starts from its own checkpoint |

These errors are about the data or the setup, not the segment: rewriting the segment does not fix them.
