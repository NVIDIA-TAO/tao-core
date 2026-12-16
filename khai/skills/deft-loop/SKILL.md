---
name: deft-loop
description: >-
  Run a teacher's DEFT loop as workflow segments: the baseline, then one round per segment (gap
  analysis, mining or synthetic data generation, training, evaluation, keep best), and when to stop
  the rounds. Load it when the plan waits for an attempt's baseline or a segment ended.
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
2. Otherwise, run the next round only when all of these hold:
   - the round limit allows it;
   - the attempt's GPU hours used (the last line of the reason) plus what the last round used still
     fit in its allowance: a round that passes it is cancelled midway, its work lost. A round uses
     about the difference between its segment's `attempt_gpu_hours` and the one before;
   - the rounds still help: stop after two rounds in a row that kept the previous checkpoint.
3. Otherwise this teacher is done: the next teacher (the `next-teacher` skill) when the catalog has an
   untried one that could fit, else `finish` with `exhausted`.

Say in your report which of these applied, with the numbers from the digest.

## A failed or cancelled segment

- `segment_failed` with a step error: read the failed step's `step_logs` before you decide. When the
  cause is in the segment (a wrong input or param), fix it and run the segment again once, under a
  new name (`round-3b`). When it is outside the segment (the data, the model files, the worker),
  do not retry: `finish` with `exhausted` and name the cause and its evidence id in the report.
- A rate limit, a killed Job or a stopped worker fails the plan instead, which resumes by itself or
  when the user resumes it; you are not woken for it.
- `segment_cancelled`: you cancelled it, or it passed the attempt's GPU allowance. Without the
  allowance, this teacher is done (step 3 above).
