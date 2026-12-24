---
name: deft-keep-best
description: End a DEFT round by deciding which checkpoint to keep, with KHAI's keep-best rule (select.checkpoint.best, a deterministic host step). The round's candidate replaces the kept checkpoint only if it is strictly better under the KPI on comparable proxy evaluations. Also reports whether the KPI is now met, which is the main stop condition. Use after every round's evaluate, to set or read the KPI, or to decide whether the loop is done. Part of the deft skill set, whose master skill is deft.
---

# deft-keep-best: keep the better checkpoint

**Runs as:** a fixed rule in KHAI (`choose_checkpoint` with `kpi.better`), not a Job. deft.py
runs KHAI's code inside the pytorch image with `--network none`. **Comes after:** the round's
evaluate. **Feeds:** the next round (the kept checkpoint and the kept evaluation) and the stop
check.

## When to use

At the end of every round. The `previous` is the last keep-best step, or the baseline evaluate
before round 1. The `candidate` is this round's evaluate. Never pass a benchmark evaluation.

## In KHAI

Step cards (`skill.yaml`): `deft-keep-best/check` and `deft-keep-best/keep`. Both read the target of the
plan themselves.

- `check` stands before the loop, on the baseline. When the start model reaches the target already, no
  round starts (`target_met`).
- `keep` ends each round: `best: ${vars.best}`, `candidate: ${steps.evaluate.outputs.evaluation}`. Its output
  `best` is the `next` value of the loop's `best`. It ends the loop with `target_met` or `no_gain`.

## Inputs

| Input | Value |
|---|---|
| `previous` | The kept evaluation (an EvaluationResult) |
| `candidate` | The new evaluation |
| `kpi` | `binding.json` `kpi`, which `init --kpi` sets and KHAI checks |

**The KPI** (checked at `init`): `{"objectives": [{"metric", "target"?, "direction"?}],
"guards": [...]}`.

- The first objective ranks. A metric must be one the model reports (`binding.json`
  `metrics`: `retrieval_map`, `recall_at_1`, `recall_at_5`).
- The direction comes from the task (all three metrics are maximized), and a target must lie
  within the metric's bounds ([0, 1]).
- An objective without a target only ranks. Without `--kpi`, the model's primary metric
  (`retrieval_map`) ranks with no target, so "KPI met" never becomes true and only the round
  limit ends the loop.
- Guards are `{task?, metric, min?, max?}`. An in-task guard (no `task`, or the objectives'
  task) must hold on the evaluation, like `{"metric": "recall_at_1", "min": 0.5}`. A `system`
  guard (`{"task": "system", "metric": "latency_ms", "max": 5}`) is a deployment limit: DEFT
  never measures it, so keep-best ignores it, and a met KPI with one hands the run over to the
  Model Gear.

## The rule

1. The two evaluations must be comparable. Their provenance must have the same `dataset`,
   `dataset_role` and `binding_digest`, and their `protocol` must match. Otherwise the step
   fails: "Checkpoint comparison requires matching <key>". This happens when the proxy was
   snapshotted again, the binding config changed, or one evaluation is on the benchmark.
2. The candidate wins only if it is strictly better. More objectives met wins first. Then the
   first objective's value decides, in its direction. A tie keeps the previous one.
3. The KPI is met (KHAI's `kpi_met`) when every objective with a target reaches it and every
   in-task guard holds on the kept evaluation. `system` guards are not checked.

## Output: the result document

`{schema_version, accepted, checkpoint, evaluation}`:

- `accepted`: true when the candidate was kept.
- `checkpoint`: the kept checkpoint Ref (`evaluation.provenance.checkpoint`).
- `evaluation`: the kept EvaluationResult, unchanged.

Later steps take a keep-best step wherever they need the kept checkpoint (`mine --checkpoint`),
the kept evaluation (`analyze --evaluation`, `mine --embeddings`) or the previous result (the
next keep-best's `--previous`).

## Then: the stop check

deft.py prints `kept the candidate` or `kept the previous checkpoint`, the kept metrics, and
`KPI met: True` or `False`. Then apply the master skill's stop table:

- `KPI met: True`: stop and deliver `results/<name>.json` `checkpoint`. If the KPI has
  `system` guards, hand that checkpoint over to the Model Gear instead.
- The round limit is reached: stop.
- This round kept the previous checkpoint: stop (KHAI's default patience is one round).
- Otherwise: the next round, analyzing this step's kept evaluation.

## Run it

```
python3 $DEFT keep-best --name round-1-best --previous baseline --candidate round-1-eval
python3 $DEFT keep-best --name round-2-best --previous round-1-best --candidate round-2-eval
```

Without deft.py, call KHAI's
`khai.harness.cv.runner.gears.common.decisions.checkpoints.choose_checkpoint({"previous", "candidate", "kpi"})`
and, from `khai.harness.cv.runner.gears.common.decisions.checker`,
`kpi_met(Check(kpi, metrics, None, Progress(round=0, rounds=0)))`. Both are pure Python with no
I/O.

## Real run (small PAS set, KPI `retrieval_map` >= 0.95)

| Step | Previous mAP | Candidate mAP | Kept | KPI met |
|---|---|---|---|---|
| round-1-best | 0.5655 (baseline) | 0.6309 | candidate | no |
| round-2-best | 0.6309 | 0.6736 | candidate | no |

Both checkpoints were scored once on the held-out benchmark (3,924 rows) after the loop:

| Checkpoint | retrieval_map | recall_at_1 | recall_at_5 |
|---|---|---|---|
| start | 0.6422 | 0.5421 | 0.8146 |
| kept after round 2 | 0.7427 | 0.6530 | 0.9033 |

Examples: `examples/result.json` (round 2, shortened) and `examples/kpi.json` (the checked KPI).
