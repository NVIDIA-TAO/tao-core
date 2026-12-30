# evaluate: score a checkpoint on the proxy set

## What it does and why

The evaluate step scores one checkpoint on the proxy set with the task's shared evaluation and reports the
task's metrics. Every number the loop decides on comes from this step: the baseline, each round's
candidate, keep-best's comparison and the gap analysis input. Using one evaluation protocol for every
checkpoint is what makes two rounds comparable.

It also saves what the next round needs, so the proxy set is scored once per checkpoint: per-sample
measurements (`measurements.json`), one embedding per proxy row (`embeddings.npy`) and an analysis request
that names its records by reference (`khai/core/cv/schema/packs.py`, `OutputFile`;
`docs/harness/decisions.md`, "One proxy pass per checkpoint").

## When it runs

- **Baseline**: once per attempt, of `@start`. It is the first kept checkpoint, which round 1 analyses.
- **Every round**: of the round's trained checkpoint (`@train`), right before keep_best.
- Never on the benchmark: `role:benchmark` is refused in every segment. The sealed benchmark is scored once
  per plan, outside the loop, with its own allowance (`planner.plan.final_benchmark_gpu_hours`, 1.0 GPU hour;
  selection policy `best_proxy_then_one_final_benchmark`, `khai/core/cv/defaults.py`).

## Inputs and outputs

| | Segment step (`op: evaluate`) | Workflow step (`step: evaluate`) |
| --- | --- | --- |
| checkpoint | `checkpoint`: `@start`, `@best`, a train or keep_best step | `of`: `checkpoint`, `candidate`, `students`, `student` |
| data | `dataset`: `role:proxy` | `role` (default `proxy`) |
| stop | none | `stop_at_kpi` (default true; the DEFT workflows set false) |
| result | `metrics` on the proxy set, the evaluation | slot `evaluation` |

Sources: `khai/skills/workflow/SKILL.md`, `khai/core/cv/workflows/steps/common.yaml`.

For `embedding.retrieval.v1` (`siglip2-pas`) the metrics are `retrieval_map`, `recall_at_1` and
`recall_at_5`, all maximized, in [0, 1], averaged over evaluable queries; the protocol is
`khai-retrieval-cosine-map.v2`, in which PAS rows of several source datasets rank only their own dataset's
gallery (`khai/core/cv/catalog/tasks/embedding/retrieval.yaml`).

## Procedure

1. Baseline segment: run [templates/baseline.json](../templates/baseline.json) as it is.
2. Round segment: `{"id": "eval", "op": "evaluate", "in": {"checkpoint": "@train", "dataset": "role:proxy"}}`
   after the train step, then keep_best on `@eval`.
3. Read the digest's eval line: the metrics and the evidence id (`round-2.eval`).

## Settings that change it

- `kpi.objectives`: which metric is the KPI and its target (a metric the task profile reports; its
  direction comes from the task). Guards (`kpi.guards`) with `task: system` (latency, memory) are not
  measured by segments.
- Request `scoring`: per-task options, validated by the task profile. For retrieval: `trace_depth`
  (default 0); with it, each evaluable query also reports `top_ids` and `gt_ids`, and the metrics do not
  change.
- `packs.scoring.retrieval.block_scores` (search x gallery scores ranked at once; memory per block) and
  `packs.scoring.tolerance` in `defaults.py`.
- The teacher's binding configuration (`data_gear.config`), for example `evaluate.num_workers`, which is a
  runtime setting and does not change the result.

## What to check

- The baseline metric is plausible for the start weights. A score near 0 often means a wrong data format,
  wrong `identity` labels, or a checkpoint that did not load.
- Every evaluation of the plan uses the same proxy snapshot and protocol. keep_best refuses to compare two
  evaluations of different data, role, binding or protocol.
- The noise level: how much the KPI moves for one changed query (1 / number of evaluable queries for
  `recall_at_1`). A round's gain below that is not a gain you can trust.

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| segment refused: `role:benchmark` | the sealed benchmark named in a step | use `role:proxy` |
| keep_best fails "Checkpoint comparison requires matching ..." | two evaluations on different data or bindings | evaluate both checkpoints on `role:proxy` of the same plan |
| evaluate Job out of memory | large gallery or batch | a smaller `evaluate.batch_size` in the teacher's configuration (siglip2 default 128); it is a plan change, so it needs a replan the user approves |
| baseline metric 0 or near 0 | labels or format wrong; queries with no relevant gallery item | check `identity` and `role` in the proxy rows; run the dataset checker script |
