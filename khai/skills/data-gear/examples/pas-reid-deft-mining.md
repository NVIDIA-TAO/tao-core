# Example: PAS person retrieval, DEFT loop with mining

A user wants `siglip2-pas` to retrieve people by attribute-aware identity better on their camera data, and
has a validation set, a large annotated pool and a held-out test set. No SDG profile
is configured, so every round mines.

All numbers in the outputs below are illustrative, chosen to show how to read them. Field and line names
are KHAI's.

## The request

```yaml
schema_version: 1
workflow: deft_mining
deft_mining:             # the workflow's settings, in a block named after its id
  iterations: 3
  epochs: 5
task: embedding.retrieval.v1
model: {id: siglip2-pas}
data:
  proxy: /data/pas/proxy
  mining_pool: {real: /data/pas/pool}
  benchmark: /data/pas/benchmark
kpi:
  objectives: [{metric: retrieval_map, target: 0.80}]
methods:
  mining: {name: knn_embedding, params: {max_samples: 2000}}
budget: {gpu_hours: 40}
```

- `gap_analysis` is not given: the teacher's catalog method `astra_attribute` applies, with the DEFT VLM
  (`/model deft vlm`). The proxy folder needs its `vocab/` sibling.
- `max_samples: 2000` caps each round's mined rows, so the training set grows by at most 2,000 rows a round.
- `epochs: 5` matches the `lora` preset; the plan supervisor copies it into every train step.

Before the request, check the folders ([scripts](../scripts/README.md)):

```
python3 check_dataset_layout.py proxy=/data/pas/proxy mining_pool=/data/pas/pool benchmark=/data/pas/benchmark
```

## Baseline segment

The plan supervisor runs [templates/baseline.json](../templates/baseline.json) unchanged.

| Step | Produces |
| --- | --- |
| staging (first segment) | snapshots of the three roles, `check_disjoint` passed, `check_plan` passed (binding, GPUs, start checkpoint, `mine` permitted, `vocab/` present); `pool_rows` saved |
| `baseline.eval` | `retrieval_map` 0.712, `recall_at_1` 0.804, `recall_at_5` 0.921; per-row proxy embeddings for mining |

The kept checkpoint is now `@start` with this evaluation. Targets not met, round limit 3, budget left:
run round 1.

## Round 1

```json
{"segment": "round-1", "round": 1, "steps": [
  {"id": "gap", "op": "analyze", "in": {"evaluation": "@best.eval"}},
  {"id": "mine", "op": "mine", "in": {"report": "@gap", "pool": "role:mining_pool"}},
  {"id": "generate", "op": "generate", "in": {"report": "@gap"}},
  {"id": "train", "op": "train",
   "in": {"checkpoint": "@start", "selection": ["@mine"], "generated": ["@generated", "@generate"]},
   "params": {"epochs": 5}},
  {"id": "eval", "op": "evaluate", "in": {"checkpoint": "@train", "dataset": "role:proxy"}},
  {"id": "best", "builtin": "keep_best", "in": {"candidate": "@eval"}}]}
```

| Step | Produces | Read it as |
| --- | --- | --- |
| `gap` (`astra_attribute`) | 4 weak groups, e.g. `top outer type=knee length coat`, `bottom color=beige`, `accessory=black backpack`; a root-cause ledger `RC-01`..`RC-04`; `root_cause_report_round_01.md` | the groups the round targets; check each one's size against the proxy |
| `mine-route` | "the round mines": no SDG generator configured, so every failure goes to mining | expected without `/model sdg` |
| `mine` | 2,000 rows from 310 failed queries (capped by `max_samples`) | 310 x 25 candidates, capped |
| `generate` | `count` 0 | the round mines only |
| `train` | a checkpoint trained 5 epochs from `@start` on 2,000 rows | `training.json` has per-epoch losses |
| `eval` | `retrieval_map` 0.741 | +0.029 over the baseline |
| `best` | kept: the round's checkpoint | `@best` is now `round-1.train` |

## Round 2

Same segment with `"segment": "round-2"`, `"round": 2` and `"selection": ["@trained", "@mine"]`.

| Step | Produces |
| --- | --- |
| `gap` | reads `@best.eval` (round 1's evaluation); the ledger marks `RC-02` `fixed`, the others `open` |
| `mine` | 1,600 rows; the rows mined in round 1 are excluded (`@trained`) |
| `train` | from `@start` on 3,600 rows (round 1's 2,000 plus 1,600) |
| `eval`, `best` | `retrieval_map` 0.739; not kept (0.741 stays) |

## Round 3 and the decision

Round 3 is allowed (limit 3, the hours fit, one round without a kept checkpoint). Suppose it keeps nothing
either. The rounds are then over by two rules: the round limit and two rounds in a row without a kept
checkpoint. The kept checkpoint (0.741) misses the 0.80 target, so this teacher is done; with no other
teacher in the catalog that fits, the plan supervisor finishes `exhausted`. The plan still delivers its
best Data Gear checkpoint, and its one sealed benchmark scoring (its own allowance,
`planner.plan.final_benchmark_gpu_hours`) scores that checkpoint on `/data/pas/benchmark`.

What to report: the baseline and kept `retrieval_map`, the gain per round, the rows mined per round, each
round's GPU hours (differences of `attempt_gpu_hours`), and the open causes in the last ledger, which tell
the user where more data is needed.
