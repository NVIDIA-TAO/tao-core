# Example: PAS DEFT loop that mines and generates

The same PAS teacher as in [the mining example](pas-reid-deft-mining.md), but the operator registered the
SDG services (`/model sdg`: a text-to-image endpoint and the PAS verifier), and the pool is known to lack
some clothing types. A round can now split its failures between mining and generation.

All numbers in the outputs below are illustrative. Field, line and reason texts are KHAI's.

## The request

```yaml
schema_version: 1
workflow: deft_mining
deft_mining: {iterations: 4, epochs: 5}
task: embedding.retrieval.v1
model: {id: siglip2-pas}
data:
  proxy: /data/pas/proxy
  mining_pool: {real: /data/pas/pool}
  benchmark: /data/pas/benchmark
kpi:
  objectives: [{metric: retrieval_map, target: 0.78}]
methods:
  mining: {name: knn_embedding, params: {max_samples: 1500}}
  synthetic: {name: zimage_t2i_v2, params: {milestone: 300}}
budget: {gpu_hours: 60}
```

- `zimage_t2i_v2` is also the teacher's catalog method; the request lowers its `milestone` (accepted images
  the quota plan aims at) to 300. `count` (100 per target) and the pilot `candidates` (500) stay the
  defaults. The plan fills in `vocab_dir`; the session pins `generator` and `verifier` from `/model sdg` and
  `vlm` from the DEFT profile.
- The proposal's `summary.synthetic_data` tells the user, before approval, that rounds may generate, with
  which models and how much a round makes.

## Round 1: mining only

Round 1 always mines. Its `gap` step writes the first root-cause ledger; its `mine-route` line says the
round mines, and `generate` returns `count` 0. Train, evaluate and keep_best run as in the mining example.
Suppose `retrieval_map` goes from 0.712 to 0.738 and the round is kept.

## Round 2: the router splits the failures

The segment is the template's round 2 ([templates/round.json](../templates/round.json)) with
`"params": {"epochs": 5}`. The analysis reads `@best.eval` (round 1's), gets the router's history (`round`
2, `pool_used`, `previous_ledger`) and advises per cause.

| Step | Produces |
| --- | --- |
| `gap` | ledger causes: `RC-01` `top outer type=knee length coat` (open, suggestion `generate`), `RC-02` `bottom color=beige` (fixed), `RC-03` `accessory=black backpack` (open, `mine`), `RC-05` `top outer type=hoodie` (open, `generate`) |
| `mine-route` | `RC-01, RC-05, advised generate and made by the generator, hold 34% of the open failures: the round generates for them and mines the others` |
| `mine` | 1,500 rows from the failures of `RC-03` and the other open, non-generated groups |
| `generate` | synthetic rows for `RC-01` and `RC-05` in namespace `round-2`, as a training dataset snapshot; the digest names the causes |
| `train` | from `@start` on `["@trained", "@mine"]` (round 1's mined rows plus 1,500) and `["@generated", "@generate"]` |
| `eval`, `best` | `retrieval_map` 0.752; kept |

How to read it:

- The share (34 %) is how much of the open failures the generated causes hold. Both groups are in
  `SDG_GROUPS`; a cause advised `generate` that is not in `groups` would have gone to mining.
- `RC-02` is `fixed`, so its failures are not counted in the share.
- Check the next round's ledger: `RC-01` and `RC-05` should fall in error rate on the real proxy set. Check
  neighbouring groups too (for example other top outer types), which synthetic coats can disturb.

## Round 3 and on

- If generation helped, the analysis may keep advising it for open causes; the synthetic sets accumulate in
  `@generated`, so every later round trains on all of them.
- If round 3's candidate is not kept and round 4's is not either, stop: two rounds in a row without a kept
  checkpoint.
- Before each round, check the budget with [round_budget.py](../scripts/README.md). A generating round costs
  more than a mining round (endpoint time and a larger training set), so the last mining round's cost
  underestimates it.

## What can go wrong here

| Digest shows | Meaning | Action |
| --- | --- | --- |
| `..., but no generator is configured (/model sdg): every failure goes to mining` | the SDG profile was missing when the segment was created | expected if the operator removed it; rounds keep mining |
| `no cause advised generate is one the generator can make: every failure goes to mining` | the advised groups are not in `groups` | mining continues; tell the user which groups need real data |
| generate step failed on its endpoint | the text-to-image or verifier service is unreachable from the worker | the cause is outside the segment, so rewriting it does not help: report it with the step's error; the operator fixes the service (it must not listen on 127.0.0.1 only) |
| synthetic causes stay open, KPI flat | the synthetic images do not transfer to the cameras | report it; a plan command can exclude those targets (`exclude`) |
