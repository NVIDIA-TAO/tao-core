---
name: deft-loop
description: >-
  Run a teacher's DEFT loop as workflow segments: the baseline, then one round per segment (gap
  analysis, mining or synthetic data generation, training, evaluation, keep best), and when to stop
  the rounds, when the Model Gear runs instead, and what ends a teacher. Load it when the plan waits
  for an attempt's baseline, or a segment or a gear stage ended.
---

# The DEFT loop

The loop improves the teacher on its own failures. Each round analyses where the kept checkpoint
fails on the proxy set, gets more data for those failures (it mines mining-pool samples like them, or
generates synthetic ones), trains on them, evaluates the new checkpoint on the proxy set and keeps it
only if it scores better on the KPI. The `workflow` skill has the segment format and the tools; load
it too.

## The plan's settings

Read them once per attempt with `plan` (the current revision's `gears`):

- `data_gear.iterations`: the round limit. Rounds are numbered from 1, and a later round is refused.
- `data_gear.epochs`: the epochs of every train step (its `params.epochs`). The user approved it:
  never change it. When it is not set, leave `epochs` out.
- `kpi` and `budget.gpu_hours`: the target and the GPU allowance.

## The baseline

When the plan's reason is `attempt <n> started: run its baseline segment`, run the `baseline.json`
template of this skill (`skill_load` with `file`) as it is: one evaluation of `@start` on the proxy
set. It is the first kept checkpoint, which round 1 analyses.

## A round

Run the `round.json` template for round `n`: name it `round-<n>`, set `round` to `n` and `epochs` to the
plan's. Round 1 has trained nothing yet, so its train `selection` is `["@mine"]`; from round 2 it is
`["@trained", "@mine"]`. Keep `generated` as the template has it in every round.

- Every round has both a mine and a generate step. The engine's router chooses one of them from the
  gap analysis' advice (round 1 always mines): the other returns nothing. Do not drop either step and
  do not choose yourself; the digest's `-route` line says what the round did and why.
- Every round trains from `@start` on every sample mined and generated so far, not from the previous
  round's checkpoint: each round's model learns from one consistent training set, and a weak round does not
  carry over.
- The gap analysis reads `@best.eval`, the kept checkpoint's evaluation, so it always analyses the
  best model so far.
- Keep the plan's methods. Give a step a `method` only when a plan command asks for another one.

## After a segment ended

Read its digest (the plan's `reason`, also in `workflow_status`). The `keep_best` line says whether
the round's checkpoint was kept and gives the kept checkpoint's metrics. The attempt's values in
`status` (its `data` stage) are the kept checkpoint's: judge them as your instructions say. Then:

1. Every target met: `finish` with `candidate_found`.
2. The status has `model_gear_due` (the kept checkpoint meets the KPI, but a `latency` or `memory`
   target is not met; the segments measure neither, so a plan with such a target always gets here
   once its KPI is met): call `model_gear` (see "The Model Gear" below). No more rounds: they would
   only spend the GPU hours the Model Gear needs, and KHAI refuses them (`model_gear_due`).
3. Otherwise, run the next round only when all of these hold:
   - the round limit allows it;
   - the attempt's GPU hours used (the last line of the reason) plus what the last round used still
     fit in its allowance: a round that passes it is cancelled midway, its work lost. A round uses
     about the difference between its segment's `attempt_gpu_hours` and the one before;
   - the rounds still help: stop once a round kept the previous checkpoint (KHAI's default patience is
     one round).
4. Otherwise this teacher is done: the next teacher (the `next-teacher` skill) when the catalog has an
   untried one that could fit, else `finish` with `exhausted`.

Say in your report which of these applied, with the numbers from the digest.

## A failed or cancelled segment

- `segment_failed` with a step error: read the failed step's `step_logs` before you decide. When the
  cause is in the segment (a wrong input or param), fix it and run the segment again once, under a
  new name (`round-3b`). When it is outside the segment, do not retry the segment:
  - the teacher's model files (its checkpoint missing, corrupt or failing its sha256): this teacher
    is done (step 4 above): another teacher starts from its own checkpoint;
  - the data or the worker: every teacher would fail the same way: `finish` with `exhausted`.

  Name the cause and its evidence id in the report.
- A rate limit, a killed Job or a stopped worker fails the plan instead, which resumes by itself or
  when the user resumes it; you are not woken for it.
- `segment_cancelled`: you cancelled it, or it passed the attempt's GPU allowance. Without the
  allowance, this teacher is done (step 4 above).

## The Model Gear

When `status` shows `model_gear_due`, judge the attempt's `data` stage (its kept checkpoint) as your
instructions say and call `model_gear` with that judgment and a reason that names the missed target,
e.g. "accuracy met, latency not measured by the segments: find a deployable model for the target".
The Model Gear runs as a stage of its own from the kept checkpoint: it fits the teacher to the
deployment target and, when the teacher does not fit, searches and distils a student, then measures
the deployed model's accuracy, latency and memory there. When it ended (`attempt <n> model gear
succeeded` or `failed`), judge its `model` stage:

- every target met: `finish` with `candidate_found`, `candidate: {attempt, stage: "model"}`;
- not met, or it failed (read its step error with `attempt`): this teacher is done (step 4 above).

The attempt runs no more rounds after its Model Gear (`model_gear_started`).

## A plan of gear stages

On a site whose plans run gear stages (the status has no `segments`), each attempt's Data Gear stage
runs the whole loop above by itself; you write no segment. When it ended (`attempt <n> data gear
succeeded`), judge its `data` stage and decide with steps 1, 2 and 4 above. When it failed
(`attempt <n> data gear failed`), read its failed step's error with `attempt`:

- the teacher's model files (its checkpoint missing, corrupt or failing its sha256, or the error code
  `invalid_checkpoint`), or another step of that teacher (its training ran out of memory): this
  teacher is done (step 4 above): propose the next untried teacher, citing the failed step and its
  error in the reason; finish `exhausted` only when no untried teacher is left or the budget is used;
- the data or the worker: every teacher would fail the same way: `finish` with `exhausted`.
