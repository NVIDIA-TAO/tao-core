---
name: workflow
description: >-
  Write, check, run and inspect a workflow segment: its JSON format, the op and builtin steps and
  their inputs, references such as @best and role:proxy, the workflow tools and their errors. Load
  it before your first workflow_validate or workflow_run of a wake-up.
---

# Workflow segments

A segment is a short list of steps that runs straight through on the plan's GPU worker, stopping at
the first failed step. You write one segment at a time; when it ends, the plan waits for you again
and its digest is the plan's `reason`. Segments are checked and compiled by `khai/harness/cv/segments.py`
and run by `CvService.run_segment` (`khai/harness/cv/loop/service.py`). On a site whose plans run gear
stages, there are no segments (`segments_not_enabled`).

```json
{"segment": "round-2", "round": 2, "steps": [
  {"id": "gap", "op": "analyze", "in": {"evaluation": "@best.eval"}},
  {"id": "mine", "op": "mine", "in": {"report": "@gap", "pool": "role:mining_pool"}}
]}
```

- `segment`: its name, unique in the attempt: `a-z`, `0-9` and `-`, starting with a letter, at most
  32 characters. `start`, `best` and `trained` are taken (also as the part before the first `-`, such as
  `best-2`). To run a failed segment again with a fix, give it a new name (`round-2b`).
- `round`: the DEFT round it runs, from 1 up to the plan's round limit; leave it out for the baseline.
- `steps`: 1 to 32 steps, each with an `id` (`a-z`, `0-9` and `_`, starting with a letter, at most 32
  characters, unique in the segment), exactly one of `op` or `builtin`, its inputs `in`, and optionally
  `params` and `method`. No other field is accepted, in a step or in the segment.

## Procedure

1. Load this skill (and `deft-loop` for a DEFT plan) before your first `workflow_validate` or
   `workflow_run` of a wake-up.
2. Read the plan's `workflow` in `status`, and the last digest in its `reason`.
3. Write the segment. For the DEFT loop, start from the `deft-loop` templates (`baseline.json`,
   `round.json`).
4. Call `workflow_validate`. Fix every problem it lists, then validate again until `problems` is empty.
5. Call `workflow_run` with a new `idempotency_key`. Report what you ran and stop: the plan wakes you when
   the segment ends.
6. On the next wake-up, read the digest. Read `step_result` only when the digest does not say what you
   need, and `step_logs` for a failed step.

## Steps

| Step | Inputs (required in bold) | Params | Result |
| --- | --- | --- | --- |
| `op: evaluate` | **`checkpoint`**: `@start`, `@best`, a train or keep_best step; **`dataset`**: `role:proxy` | none | `metrics` on the proxy set |
| `op: analyze` | **`evaluation`**: an evaluate step, `@best.eval`, a keep_best step | with a `method` only | failure groups (`failures`, `sample_count`) |
| `op: mine` | **`report`**: an analyze step; **`pool`**: `role:mining_pool`; `checkpoint` (default `@best`); `exclude`: `@trained` (the default) | the mining method's, or with a `method` | `count` rows mined |
| `op: generate` | **`report`**: an analyze step | with a `method` only | `count` synthetic rows made (0 when the round mines) |
| `op: train` | **`checkpoint`**; **one of** `selection`: a mine step, `@trained`, or a list of them, **or** `training`: `role:training` (a training set the user gave); `generated`: a generate step, `@generated`, or a list of them; `validation`: `role:proxy` (the default) | `epochs`, `hyperparameters` | a trained `checkpoint` |
| `builtin: keep_best` | **`candidate`**: an evaluate step | none | the kept checkpoint: the candidate only if it beats the kept one on the KPI |

- A train step trains on one selection made of every item of its `selection` list.
- A mine step always holds the sealed benchmark out and, by default, skips every sample already
  trained on. It searches the pool from the queries of the report's failure groups only: the engine
  routes every failure group of the report to mining first, as the DEFT recipe does, not every failed
  query. A report with no failure group stops the segment before mining (`stopped early:
  no_proxy_failures`): nothing on the proxy set is left to fix.
- A generate step makes synthetic training rows for the report's failure groups. A mine and a generate
  step on the same report share one router, which splits the round's failures: the groups the gap
  analysis advised generating that the generator can make go to generation, when the user registered
  its services (`/model sdg`), and every other group to mining, so a round may do both. A step that
  gets no failure runs and returns nothing (`count` 0). You never choose: write both steps and the
  router decides.
- A train step trains on its selection and on every synthetic set of its `generated` list.
- `method`: only analyze, mine and generate steps take one, and it is that module's method for this
  segment only (one method per module in a segment). Without it, the plan's methods apply.
- Only the steps the approved plan allows can run (`the approved plan does not allow <kind>`). Mine and
  train steps need the plan's data roles to have passed `check_disjoint`.
- The builtins `freeze` and `benchmark_score` are planned but not built yet (`builtin <name> is not built
  yet`).

## References

Inputs name values only through references, never paths:

| Reference | Value |
| --- | --- |
| `@<step>` | a step earlier in this segment |
| `@<segment>.<step>` | a completed step of an earlier segment of this attempt, e.g. `@round-1.eval` |
| `@start` | the plan's start checkpoint (the teacher's weights) |
| `@best`, `@best.eval` | the kept checkpoint and its proxy evaluation: the last keep_best result, else the baseline (the first evaluation of `@start`) |
| `@trained` | the selection the last train step trained on (every sample so far when each round trains on `["@trained", "@mine"]`) |
| `@generated` | every synthetic set the plan made so far (empty before the first one) |
| `role:<name>` | a data role of the plan: `role:proxy`, `role:mining_pool`, `role:training` |

`role:benchmark` is always refused: the sealed benchmark is never used for tuning. `@best`,
`@best.eval` and keep_best need a baseline first. `@trained` is refused before anything was trained.

## The plan's workflow

`status` gives the plan's `workflow`: its `id`, the kinds of its `baseline`, `round` and `final`
steps in order, its `rounds` limit and `ends_as`, the kinds `finish` may give. A workflow whose
round mines and trains is the DEFT loop: run it as the `deft-loop` skill says. Any other workflow
runs its own steps, once each, then you `finish`:

- **Gap analysis** (`baseline: [evaluate]`, `final: [analyze]`): one segment, `evaluate` of `@start`
  on `role:proxy`, then `{"id": "gap", "op": "analyze", "in": {"evaluation": "@eval"}}`.
  **Evaluation** alone (`baseline: [evaluate]`): the same segment without analyze.
- **Training** (`round` starts with `train`): the baseline segment when the workflow has one, then
  one segment with `"round": 1`: `train` from `@start` on `"training": "role:training"` with the
  epochs the plan's request gives (`plan`), then `evaluate` of `@train` on `role:proxy` when
  `round` lists evaluate, then `keep_best` of that evaluation when it lists keep_best.
- Once every step ran, `finish`. With `ends_as: ["completed"]` finish `completed`, judging the
  attempt's values as usual: the plan reports what it measured and delivers what it made (a
  training plan, the checkpoint it trained). Otherwise finish `candidate_found` or `exhausted`.

### Examples

A gap analysis, in one segment:

```json
{"segment": "baseline", "steps": [
  {"id": "eval", "op": "evaluate", "in": {"checkpoint": "@start", "dataset": "role:proxy"}},
  {"id": "gap", "op": "analyze", "in": {"evaluation": "@eval"}}
]}
```

A training workflow's round, for a plan whose request gives 3 epochs and whose `round` lists evaluate
and keep_best:

```json
{"segment": "round-1", "round": 1, "steps": [
  {"id": "train", "op": "train", "in": {"checkpoint": "@start", "training": "role:training"},
   "params": {"epochs": 3}},
  {"id": "eval", "op": "evaluate", "in": {"checkpoint": "@train", "dataset": "role:proxy"}},
  {"id": "best", "builtin": "keep_best", "in": {"candidate": "@eval"}}
]}
```

## Tools

- `workflow_validate` (`plan_id`, `segment`): every problem with the segment, at once; nothing runs.
  Fix them all, then run it.
- `workflow_run` (`plan_id`, `segment`, a new `idempotency_key`): runs it. Allowed only while the plan
  waits for you; the plan is `running` until the segment ends.
- `workflow_status` (`plan_id`): the plan's status and reason, its `segments` (each one's attempt,
  status, digest and `attempt_gpu_hours`: the GPU hours its attempt had used by its end, so a
  segment's own is the difference from the one before) and the running one's progress (`active`).
- `step_result` (`plan_id`, `ref` = `<segment>.<step>`): a completed step's whole result. Read it
  only when the digest does not say what you need, and before `finish`: once the plan ends, what
  its segments made is removed (`loop_finished`), and only the digests stay.
- `step_logs` (`plan_id`, `ref`): a step's latest Jobs: their folder, error and the end of their
  operation log. Read it for a failed step.
- `workflow_cancel` (`plan_id`, a new `idempotency_key`): stops the running segment; the plan then
  waits for you.

## The digest

The first line says how the segment ended (`segment_ended`, `segment_failed`, `segment_cancelled`),
how many steps succeeded and how long it ran. Each step then has one line: its kind, its key numbers
or its error, and its evidence id (`round-2.eval`), which `step_result` and `step_logs` take. A mine
line says how many failed queries it searched from, a generate line how many synthetic rows it made
and for which causes. A line `<step>-route: the round mines|generates: <reason>` gives the router's
choice with the share of the open failures it is based on. A segment a step stopped before its end has the
line `stopped early: <reason>`. A failed segment has a `reason:` line with the error. The last line of
the plan's reason is the GPU hours the attempt has used of its allowance.

## Errors

| Code | Meaning | What to do |
| --- | --- | --- |
| `segment_refused` | The segment has problems (`details.problems`, all of them) | Fix every one and run it again |
| `plan_not_waiting` | A segment is running, or the plan ended | Report the running segment; act on the next wake-up |
| `budget_exhausted` | The attempt used its GPU allowance | No more segments for this teacher: next teacher or `finish` |
| `no_running_segment` | `workflow_cancel` found nothing running | Nothing to cancel |
| `unknown_step`, `no_result` | No such step in the latest attempt, or it has no result | Check the evidence id in the digest |
| `segments_not_enabled` | This gateway runs plans as gear stages | Report it; do not retry |

## Checks before `workflow_run`

- `workflow_validate` returned no problems for this exact segment.
- The name is new in this attempt; a retry has a new name (`round-2b`).
- `round` is the next round, within the plan's limit; the baseline has none.
- Every input is a reference (`@...` or `role:...`), never a path.
- No step reads `role:benchmark`.
- `epochs` is the plan's, or left out when the plan sets none.

## Common mistakes

These are the problems `workflow_validate` reports for them:

| Mistake | Problem reported |
| --- | --- |
| Reusing a name for a retry | `segment <name> already ran; give a retry a new name, such as <name>b` |
| A path instead of a reference | `<step>.<input>: '<value>' is not a reference (@step, @start, role:...)` |
| `@train` before the train step | `<step>.<input>: @train names no earlier step of this segment` |
| `@best` before the baseline | `<step>.<input>: @best needs a baseline: evaluate @start on role:proxy first` |
| `@trained` in round 1 | `<step>.<input>: nothing has been trained yet, so @trained is empty` |
| `role:benchmark` | `<step>.<input>: the sealed benchmark is scored only by benchmark_score, after freeze` |
| A train step with both `selection` and `training` | `<step>: train needs exactly one of selection or training` |
| `params` on analyze or generate without a `method` | `<step>: params need the method they belong to` |
| `params` on evaluate or keep_best | `<step>: evaluate takes no params`, `<step>: keep_best takes no params` |
| Both `op` and `builtin`, or neither | `<step>: give exactly one of op or builtin` |
| A round past the limit | `round <n> is past the plan's limit of <rounds> rounds` |
