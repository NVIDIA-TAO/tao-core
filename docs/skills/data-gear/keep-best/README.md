# keep-best: keep the candidate only if it is better

## What it does and why

keep_best compares the round's candidate evaluation with the kept one and keeps the candidate only if it is
strictly better under the KPI: more objectives met first, then the first objective's value. Otherwise the
previous checkpoint stays. This is what makes the loop safe to run for several rounds: a round can only
replace the best model with a better one, and the next round's gap analysis and mining read the kept
checkpoint (`khai/harness/cv/runner/gears/common/decisions/checkpoints.py`, `choose_checkpoint`).

## When it runs

Last step of every round, after the candidate's evaluation. Without a baseline first, keep_best and `@best`
are refused. Before any keep_best, `@best` is `@start` and `@best.eval` the baseline evaluation.

## Inputs and outputs

- Segment step: `{"id": "best", "builtin": "keep_best", "in": {"candidate": "@eval"}}`. It takes no params.
- Workflow step: `keep_best` (component kind `checkpoint-selector`); needs `accepted` and `evaluation`;
  gives `checkpoint`, `accepted`, `analysis_request` (`khai/core/cv/workflows/steps/common.yaml`).
- Output: `{accepted, checkpoint, evaluation}` of the kept one. The digest's `keep_best` line says whether
  the round's checkpoint was kept and gives the kept checkpoint's metrics; the attempt's `data` stage
  values in `status` are the kept checkpoint's.

## Procedure

1. Write the step exactly as in [templates/round.json](../templates/round.json).
2. After the segment, read the `keep_best` line. Count the rounds in a row that kept the previous
   checkpoint: after two, stop the rounds for this teacher (`khai/skills/deft-loop/SKILL.md`).
3. Judge the kept checkpoint against the plan's targets, as the [SKILL](../SKILL.md) says.

## Settings that change it

- `kpi.objectives`: the metrics compared and their order; the first objective breaks ties among candidates
  that meet the same number of objectives. Its direction comes from the task profile.
- `kpi.guards`: in-task guards count in "met"; `system` guards (latency, memory) are not measured by
  segments and stay null.
- In a gear-stage run, `decisions.no_gain_patience` (1 when left out): the KPI & Config checker ends the
  loop with `no_gain` after that many rounds in a row without a kept candidate
  (`khai/harness/cv/runner/run_spec.py`, `docs/harness/decisions.md`). In segments, the supervisor applies
  the two-round rule above instead.

## What to check

- Comparable evaluations: keep_best fails ("Checkpoint comparison requires matching ...") unless both
  evaluations used the same data, role and binding under the same protocol.
- Size of the gain against proxy noise. "Strictly better" accepts any gain, even one query. When the gain
  is below the noise level of the proxy set (see [evaluate](../evaluate/README.md)), report it as such.
- Over many rounds, the proxy score of the kept checkpoint is optimistic: it was picked as the maximum of
  several noisy scores on the same set. Only the sealed benchmark, scored once at the end, is an unbiased
  estimate.

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| refused: keep_best without a baseline | no baseline segment ran for this attempt | run the baseline first |
| "Checkpoint comparison requires matching ..." | candidate evaluated on another role or binding | evaluate `@train` on `role:proxy` |
| "... requires the same evaluation protocol" | the task protocol changed between evaluations | evaluate both under the plan's current protocol; report it |
| kept checkpoint never changes | every candidate worse: off-target data or too much synthetic data | see [mine](../mine/README.md) and [generate](../generate/README.md); stop after two such rounds |

Background: [epochs and early stopping](../references/epochs-and-early-stopping.md),
[dataset splits and leakage](../references/dataset-splits-and-leakage.md).
