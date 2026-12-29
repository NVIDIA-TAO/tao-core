# templates: the baseline and round segments

[baseline.json](baseline.json) and [round.json](round.json) are copies of the templates the current skill
uses (`khai/skills/deft-loop/baseline.json`, `round.json`). The plan supervisor runs them with
`workflow_run` after filling in the round's values. The segment format itself is in the `workflow` skill
(`khai/skills/workflow/SKILL.md`); the checks below are from `khai/harness/cv/segments.py`.

## baseline.json

```json
{"segment": "baseline", "steps": [
  {"id": "eval", "op": "evaluate", "in": {"checkpoint": "@start", "dataset": "role:proxy"}}]}
```

| Field | Meaning | Change it? |
| --- | --- | --- |
| `segment` | the segment's name, unique in the attempt (`a-z`, `0-9`, `-`, starting with a letter, at most 32 characters; `start`, `best`, `trained` are taken) | no |
| no `round` | a baseline is not a DEFT round | do not add one |
| `steps[0].id` | `eval`: the step's id (`a-z`, `0-9`, `_`), the evidence id is `baseline.eval` | no |
| `steps[0].op` | `evaluate`: one khai-op Job | no |
| `in.checkpoint` | `@start`: the plan's start checkpoint (the teacher's weights) | no |
| `in.dataset` | `role:proxy`: the validation set; `role:benchmark` is always refused | no |

Run it as it is when the plan's reason is `attempt <n> started: run its baseline segment`. Its evaluation is
the first kept checkpoint (`@best.eval` for round 1). As the plan revision's first segment, it also stages
and checks the data (see [data](../data/README.md)).

## round.json

The template is round 2. For round `n`:

| Field | Meaning | What to set |
| --- | --- | --- |
| `segment` | `round-<n>`; a re-run after a fix gets a new name (`round-3b`) | `round-<n>` |
| `round` | the DEFT round, 1 to the plan's `data_gear.iterations` | `n` |
| `gap`: `op: analyze`, `in.evaluation: @best.eval` | gap analysis of the kept checkpoint's proxy evaluation; no new proxy pass | keep |
| `mine`: `op: mine`, `in.report: @gap`, `in.pool: role:mining_pool` | pool samples near the failures routed to mining; `checkpoint` defaults to `@best`, `exclude` to `@trained` | keep |
| `generate`: `op: generate`, `in.report: @gap` | synthetic rows for the failures routed to generation; `count` 0 when the round mines only | keep in every round |
| `train.in.checkpoint` | `@start`: every round trains the start weights | keep |
| `train.in.selection` | the samples trained on: the accumulated earlier selection plus this round's mined rows | round 1: `["@mine"]`; from round 2: `["@trained", "@mine"]` |
| `train.in.generated` | every synthetic set so far plus this round's | keep `["@generated", "@generate"]` |
| `train.params.epochs` | training epochs | the plan's `data_gear.epochs`; leave `epochs` out when the plan has none |
| `eval`: `op: evaluate` of `@train` on `role:proxy` | the candidate's proxy metrics | keep |
| `best`: `builtin: keep_best`, `in.candidate: @eval` | keeps the candidate only if strictly better under the KPI | keep |

Rules the service checks (`segment_refused` lists every broken one):

- a round past the plan's round limit, `role:benchmark` anywhere, or an op the plan does not allow;
- a reference to a later step or to a step of the wrong kind;
- mine or train before the plan's roles passed `check_disjoint`;
- one method per module per segment; `method` only on analyze, mine and generate;
- train params only `epochs` (a whole number from 1, only for a model that takes an epoch count) and
  `hyperparameters`; exactly one of `selection` or `training`.

Check a filled template with `workflow_validate` before `workflow_run`. The round-1 version of the train
step is:

```json
{"id": "train", "op": "train",
 "in": {"checkpoint": "@start", "selection": ["@mine"], "generated": ["@generated", "@generate"]},
 "params": {"epochs": 5}}
```

Here `5` stands for the plan's `data_gear.epochs`.
