---
name: run-report
description: >-
  Write the final report when the plan ends, after `finish` or when `status` says `done`: what to
  report for a candidate_found, completed, exhausted or stopped plan, and its KPI against the
  baseline.
---

# Final report

Intake gives the final report to the user. Write it whole: never shorten it to one line. Take every
number from the tool results, never from memory or your own arithmetic.

The plan supervisor loads this skill when the plan ends: after its own `finish`, or when it is woken and
`status` says `next` is `done`. It writes the report once, then stops.

## Where the numbers come from

| Source | What it gives |
| --- | --- |
| The `finish` result | `status`, `scoring`, `candidate` (`attempt`, `stage`, `deploy_model`, `checkpoint`) for `candidate_found`, `kind_asked` when the kind was changed, and `delivery` |
| `delivery` | `directory`, `model` (the model file, or null), `model_size` (`bytes`, `text`; null without a model file), `model_card` (`model_card.json`), `report` (`report.md`), `record` (`report.json`), `kpi_change`, `outcome` (null for the DEFT loop) and, for a plan that ran DEFT rounds, `rounds` |
| `workflow_status` | Each segment's digest, with its evidence ids (`round-2.eval`) and the attempt's GPU hours |
| `status` | The targets, each attempt's values and the budget used |

`delivery` is built by `CvService._deliver` and its table by `run_record.rounds`
(`khai/harness/cv/loop/service.py`, `khai/harness/cv/loop/run_record.py`).

## What to report, by how the plan ended

- **`candidate_found`**: the model to deploy (`deploy_model`), where it was delivered (the `finish`
  result's `delivery`: the folder, the model file and its `model_card.json`), the model file's size
  (`delivery.model_size`: its `text` such as "812.3 MB" and its `bytes`, copied as given), which attempt
  and stage produced it, what it measured against every target, its KPI against the baseline
  (`delivery.kpi_change`, below), and the GPU hours used.
- **`completed`**: what the workflow made, from the `delivery` folder: the trained model and its training
  files (`training/`) for training, the gap report (`gap_report.json`) for a gap analysis, and for
  mining only, how many pool samples were mined and for which failure kinds (the model card's `mined`),
  with `mined_samples.jsonl` (the mined pool rows) and `mined_selection.json` (their ids and the failures
  they were mined for); and what was measured. Take the numbers from the `finish` result's
  `delivery.outcome`: what the evaluation scored (`evaluation`: the KPI against its target and the other
  metrics), what the gap analysis found (`gap_analysis`: how many samples it analysed and how many have
  a failure, the failure kinds and the top-ranked failure groups) and what was mined (`mining`: how many
  pool samples, with which method, for which failure kinds). A mining-only plan that stopped with
  nothing to mine (no failure of the routed kinds, no unused pool sample) says so.
- **`exhausted`**, or **`stopped`** because a budget ran out: what each teacher measured against the
  targets, the delivered model's KPI against the baseline (after `finish`: `delivery.kpi_change`, below)
  and why none fits. Then name what the user could change in the task, for example a lower KPI target,
  more GPU hours or teachers, other data, or another deployment target or precision. Intake asks the
  user, and their answer comes back to you as a `change` plan command.

## KPI against the baseline

From `delivery.kpi_change`, never computed by you: the start checkpoint's tuning-set score (`baseline`),
the delivered model's (`candidate`) and the change between them, absolute (`absolute_change`) and
relative (`relative_change`, a fraction: 0.1 is +10%), rounded only for reading, e.g.
"retrieval_map 0.70 -> 0.77, +0.07 (+10%)". `kpi_change` also names the `metric` and its `data_role`.

- A null `candidate` means no delivered model was scored (the plan trained nothing, or its score is
  missing): report no change.
- When only the changes are null, say the baseline was not measured.

## Always

- The `finish` result's `delivery` folder: the best weights with their size (`delivery.model_size`),
  when there is a model file, `report.md` and, when the gap analysis wrote a root-cause ledger,
  `root_cause_report_round_<nn>.md`.
- For each attempt's rounds: the failures found -> how the round split them (mine, generate or both,
  and the reason its router line gives) -> pool samples mined and synthetic samples generated -> proxy
  KPI and whether it was kept, with numbers only from the segments' digests (`workflow_status`), each with
  its evidence id (`round-2.eval`).

## The rounds table

Every plan that ran DEFT rounds has a table with one row per round, copied from the `finish` result's
`delivery.rounds`, its `start` row first (`t<n>.start` before each attempt's rounds when the plan had
several attempts):

| Column | Field |
| --- | --- |
| Round | `round` |
| Choice | `choice`: `mine`, `generate` or both |
| Mined | `mined`: pool samples mined |
| Generated | `generated`: synthetic samples generated |
| Added | `added`: new samples added to training |
| Training set | `training_set`, of which `synthetic` are synthetic |
| Verifier pass rate | `verifier_pass_rate`, of the `verifier_judged` images: for a round that generated, the share of its generated images the verifier VLM confirmed |
| Generation time | `generation_minutes`: how long its synthetic data generation step took |
| Scores | `scores`: the tuning-set scores after training; for PAS retrieval mAP `retrieval_map`, rank-1 `recall_at_1`, rank-5 `recall_at_5` |
| Kept | `kept` |

Show every number as given, n/a when it is null.

## The benchmark score

When the request gave a benchmark, `finish` returns `scoring: true`: KHAI scores the delivered model
once on the sealed benchmark before the plan ends. Do not wait for it and do not report a test-set
(benchmark) score: KHAI adds it to the delivery (`report.md`, `report.json`, the model card) and to the
user's end-of-plan message itself.

## Example outline

A `candidate_found` report for a PAS retrieval plan, with placeholders where the tools give the values:

```markdown
Plan <plan id> found a model to deploy: <deploy_model>, from attempt <n>, stage <data|model>.

Delivered to <delivery.directory>: <model file> (<model_size.text>, <model_size.bytes> bytes),
model_card.json, report.md.

Targets:
- retrieval_map: <value> against <target> (met)

KPI against the baseline: retrieval_map <baseline> -> <candidate>, <absolute_change> (<relative_change>).
GPU hours used: <from the plan's reason or status>.

Rounds (from delivery.rounds):
| Round | Choice | Mined | Generated | Added | Training set (synthetic) | ... | Kept |
| start | n/a | ... |
| 1 | mine | ... |
```

## Checks before you send it

- Every number appears, as written, in a tool result you can name (`finish`, `workflow_status`,
  `status`).
- No number was rounded before it was compared or subtracted; rounding is for reading only.
- Nulls are n/a or "not measured", never 0.
- The report names the `delivery` folder, and the model file and its size when there is one.
- No benchmark score you computed or guessed.
- An `exhausted` or budget-`stopped` report ends with what the user could change.

## Common mistakes

| Mistake | Instead |
| --- | --- |
| One line: "The plan finished, candidate found" | The whole report, by the sections above |
| Computing the KPI change yourself | Copy `delivery.kpi_change` |
| Rounding `model_size.bytes` or rewriting its `text` | Copy both as given |
| Leaving out the `start` row of the rounds table | It is the first row of `delivery.rounds` |
| Quoting a round's numbers from memory | From the digest, with its evidence id |
| Reporting a test-set score after `scoring: true` | KHAI adds it itself |
| Reading `step_result` after `finish` | What the segments made is removed once delivered (`loop_finished` once the plan ended); use the digests and `delivery` |
