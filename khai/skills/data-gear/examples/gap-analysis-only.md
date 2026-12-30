# Example: gap analysis only

A user does not want training yet. They want to know where `siglip2-pas` fails on their PAS validation set
before they collect more data. There is no DEFT round: one evaluation, one analysis, then the plan ends
`completed`.

All numbers in the outputs below are illustrative. Field and line names are KHAI's.

## The request

Intake does not write step lists; it gives the intent and KHAI composes the workflow
(`khai/harness/cv/planner/compose.py`):

```yaml
schema_version: 1
workflow: {intent: {analyze: true}}
task: embedding.retrieval.v1
model: {id: siglip2-pas}
data:
  proxy: /data/pas/proxy
kpi:
  objectives: [{metric: retrieval_map}]
methods:
  gap_analysis: {name: astra_attribute, params: {selection: topk, weak_group_count: 8}}
```

- `analyze: true` implies `evaluate`. The composed workflow is `user_<sha8>`, titled "Gap analysis
  (composed)": `baseline: [evaluate]`, `round: []`, `rounds: 0`, `final: [analyze]`, `stops: [max_rounds]`.
- No `mining_pool`, no `benchmark`: the workflow reads only the proxy set. A KPI without a target is
  accepted for a workflow that judges no candidate.
- `astra_attribute` is the teacher's catalog method anyway; the request changes its selection to `topk` to
  list the 8 highest violation rates instead of filling a row budget. It needs the `vocab/` folder beside
  the proxy folder and a working DEFT VLM (`/model deft vlm`).

## The one segment

The `workflow` skill gives the segment for this workflow (`baseline: [evaluate]`, `final: [analyze]`):

```json
{"segment": "baseline", "steps": [
  {"id": "eval", "op": "evaluate", "in": {"checkpoint": "@start", "dataset": "role:proxy"}},
  {"id": "gap", "op": "analyze", "in": {"evaluation": "@eval"}}]}
```

| Step | Produces | Read it as |
| --- | --- | --- |
| staging | the proxy snapshot, `check_disjoint` (one role), `check_plan` (binding, GPUs, start checkpoint, `vocab/`) | a dataset error here is the data's, not the segment's |
| `eval` | `retrieval_map` 0.688, `recall_at_1` 0.781, `recall_at_5` 0.903; measurements and proxy embeddings | the start checkpoint's level on this data |
| `gap` | `failures`: 8 groups (`topk`), `sample_count` 4,812; a root-cause ledger with suggestions per cause; `gap_report` | where the model fails and what the analysis suggests |

What the groups might look like:

| Group | Queries asking for it | Top-1 violation rate | VLM-confirmed share | Suggestion |
| --- | --- | --- | --- | --- |
| `top outer type=knee length coat` | 214 | 0.46 | 0.85 | mine |
| `bottom color=beige` | 391 | 0.39 | 0.62 | generate |
| `accessory=black backpack` | 177 | 0.33 | 0.90 | mine |
| `shoe type=sandals` | 58 | 0.52 | 0.40 | generate |

## Finishing

Once every step ran, the plan supervisor finishes `completed` (`ends_as: ["completed"]`). Before `finish`,
it reads the analyze step's whole result with `step_result` (`baseline.gap`): after the plan ends, what its
segments made is removed and only the digests stay. The plan delivers no model; the run record reports the
start checkpoint's score as both start and end, and the delivery keeps the last gap report and the
root-cause ledger.

## What to tell the user

- The baseline numbers and the size of the proxy set.
- The top groups, each with its size, error rate and confirmation share. A group with a low confirmation
  share (sandals, 0.40, above) is likely partly label noise: check those labels before collecting data.
- For each "mine" group: whether the pool they plan to use has such people; for each "generate" group:
  whether it is one the synthetic method can make (`SDG_GROUPS` covers `bottom color=beige` and
  `shoe type=sandals`).
- What a DEFT plan would do next: the same analysis each round, mining or generating for these groups.

## A variant: mining without training

`workflow: {intent: {mine: true, mine_kinds: [attribute.violation]}}` with a `mining_pool` adds one round:
analyze, route (only `attribute.violation` failures; others left out), mine. The plan delivers the mined
selection (`mined_selection`) and ends `completed`; nothing is trained. `mine` together with training is
refused: that is `deft_mining`.
