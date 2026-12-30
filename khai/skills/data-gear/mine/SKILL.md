---
name: mine
description: Select real training rows for a DEFT round with the mine op (component mine.<model>, pytorch image, GPU). It embeds the mining pool with the kept checkpoint and picks the pool rows nearest to the failed proxy queries that route sent to mining, never rows already trained on or in the benchmark. Methods are knn_embedding (default), hybrid_mining and deterministic_v2. Use in every DEFT round after route, to tune how many rows a round mines, or to explain what a round selected. Part of the deft skill set, whose master skill is deft.
---

# data-gear/mine: select pool rows near the failures

**Container:** pytorch (`ghcr.io/nvidia-tao/khai-pytorch`). The data_services image cannot
run it, because mine needs the model pack to embed the pool. CUDA GPU required. No network.
**Component:** `mine.<model>` (`mine.siglip2-pas`). **Comes after:** route. **Feeds:**
accumulate and train (the selection), and the next round's mine (`exclude`).

## When to use

In every round that route sends anything to mine. Round 1 always mines. Run it on the **kept**
checkpoint: the baseline's `start` in round 1, then the last keep-best step.

## In KHAI

Step card (`skill.yaml`): `data-gear/mine`. It hands on `selection` and `count`.

- In a loop, connect `best: ${vars.best}`, `proxy`, `pool`, `gaps`, `routing: ${steps.route.outputs.to_mine}`
  and `used: ${vars.rows}`: no row is picked twice. Outside a loop, leave `used` out.
- Do not write `held_out`: KHAI connects the test set of the plan itself.
- Leave the settings out: the method and its settings come from the plan. The one line under `with:` in the
  ready file is no setting of yours: there the agent of the step before (`data-gear/review`) says how many rows the
  round may mine. Take it out together with that step, when `leave_out` in the status names `review`.
- When route sends it nothing, the step is skipped and hands on nothing.

## Input: the request (`options.request`)

| Field | Required | Value |
|---|---|---|
| `schema_version` | yes | `1` |
| `checkpoint` | yes | Ref `model-checkpoint`: the kept checkpoint |
| `proxy` | yes | The proxy bundle (the failed queries are proxy rows) |
| `pool` | yes | The mining_pool bundle |
| `heldout` | yes | `[benchmark bundle]`: data that must stay apart. The Job fails if it shares a sample or an image with the pool or the proxy (run check-disjoint first). Use `[]` if there is no benchmark |
| `configuration` | yes | The mining params, which KHAI also checks. The Job uses `options.methods.mining.params`, and deft.py keeps the two equal |
| `exclude` | yes | `[[sample ids]]`: rows already trained on (the last accumulated selection's `sample_ids`). `[]` in round 1 |
| `report` | no | Ref: the analysis's `provenance.report`. Without it, mine analyzes the proxy again by itself |
| `routing` | no | The route result. Its `mine.<model>` decisions give the seed queries (`query_sample_ids`) |
| `embeddings` | no | Ref `model-embeddings`: the proxy vectors of the evaluation that analyze read. Saves embedding the seeds again. It must come from the same checkpoint as `checkpoint` |

The Job also stages the whole pool, proxy and benchmark (13,759 objects on the small PAS set), plus the
binding `config`, `options.embedding_space` and `scoring`.

## Configuration: the method (`options.methods.mining`)

| Method | What it does | Params (image defaults) |
|---|---|---|
| `knn_embedding` (default) | For each seed query, the `top_k` nearest pool rows by cosine similarity at or above the threshold. Each pool row is kept once (for its best query), most similar first, then the list is cut to `max_samples` | `top_k` 25, `max_samples` null (no cap), `similarity_threshold` -1.0, `chunk_size` 512 |
| `hybrid_mining` | Failure neighbours with a relaxing similarity threshold, dropping near-duplicates, with an optional exploration share (siglip2's own miner) | `max_samples` null, `neighbors_per_query` 25, `candidate_multiplier` 10, `min_similarity` 0.8, `hard_min_similarity` 0.6, `similarity_step` 0.05, `duplicate_similarity` 0.995, `exploration_fraction` 0.0, `diversity_weight` 0.2, `chunk_size` 256. `hard_min_similarity` <= `min_similarity` < `duplicate_similarity`. `exploration_fraction` > 0 needs `max_samples` and the config's `mining.prompts` |
| `deterministic_v2` | PAS only. For each failed query, (n+1)//2 positive and n//2 contrast pool rows, nearest by caption | `neighbors_per_query` 25 (at least 2), `max_samples` null |

`max_samples` is the main lever on round size and train time. For example
`--params '{"max_samples": 4000}'`. `data-gear/review` says how to choose it.

## Output: the result document (Selection)

| Field | Content |
|---|---|
| `count`, `sample_ids` | The selected pool rows |
| `pool` | The pool bundle Ref (an echo) |
| `training_manifest` | Ref `training-samples.jsonl`: the selected pool rows, unchanged, in `sample_ids` order |
| `provenance` | `{binding_digest, checkpoint, dataset (proxy), embedding_space, policy (the params used), method, query_sample_ids (the seeds), excluded_sample_ids, report, selection: Ref (matches with similarity and seed per row), environment, log}` |

A mine step that route sends nothing returns `count: 0` with no Job. Train accepts a selection
with count 0 only when some generated rows are given.

## Run it

```
python3 $DEFT mine --name round-1-mine --analysis round-1-gap --routing round-1-route --checkpoint start --embeddings baseline
python3 $DEFT mine --name round-2-mine --analysis round-2-gap --routing round-2-route \
  --checkpoint round-1-best --embeddings round-1-best --exclude round-1-train-selection
python3 $DEFT mine ... --method hybrid_mining --params '{"max_samples": 4000}'
```

- `--checkpoint` names the kept checkpoint: a `checkpoint` step in round 1, then a keep-best
  step. `--embeddings` names the matching evaluation: an evaluate or keep-best step.
- `--exclude` names the last train's `<train>-selection` step, so that already-trained rows
  are not mined again.
- The benchmark, when snapshotted, is added as `heldout` automatically.
- Use `--detach` and `wait` for a big pool. Mine embeds the whole unused pool every run.

Without deft.py: `examples/job.json` is the real round-2 Job, shortened. Run it in the pytorch
image with pinned GPUs (`--gpus '"device=0"' -e CUDA_VISIBLE_DEVICES=0`)
(`../references/job-contract.md`).

## Errors (exit 20 `op_failed` unless noted)

- `role_overlap`, "Expected a <role> dataset snapshot", "Dataset cannot be empty", a missing
  image: data problems (see data-gear/data).
- "Excluded samples reference another mining pool": `--exclude` came from another pool.
- "The proxy embeddings hold N vectors for M proxy rows": `--embeddings` came from another
  dataset.
- "proxy and mining embedding dimensions differ".
- "hybrid_mining requires a prepared MiningBatch...": hybrid runs only through a model pack
  that supports it (siglip2 does).
- `model_not_in_image` (exit 20): mine was sent to the data_services image.
- Exit 2 `invalid_arguments`: an unknown param, or a param of another method.

## Real run (small PAS set: pool of 19,766 rows and 12,208 images, `knn_embedding` defaults)

| Round | Seed queries | Excluded | Selected | Job wall time |
|---|---|---|---|---|
| 1 (checkpoint `start`) | 707 | 0 | 5,906 | 127.8 s |
| 2 (kept round-1 checkpoint) | 614 | 5,906 | 5,425 | 99.7 s |

Examples: `examples/job.json` (round 2, shortened), `examples/result.json` (round 2,
shortened), `examples/selection.json` (the first matches of `provenance.selection`).
