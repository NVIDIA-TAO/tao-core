---
name: deft-evaluate
description: Score a model checkpoint on the proxy set with the evaluate op (component evaluate.<model>, pytorch image, GPU). It gives the KPI metrics (siglip2-pas - retrieval_map, recall_at_1, recall_at_5) plus the per-row predictions, the embeddings and the analysis request that the next DEFT round's analyze and mine read. Use for the DEFT baseline of the start checkpoint, after every train, or once on the benchmark set after the loop. Part of the deft skill set, whose master skill is deft.
---

# deft-evaluate: score a checkpoint

**Container:** pytorch (`ghcr.io/nvidia-tao/khai-pytorch`). CUDA GPU required (there is no
CPU fallback). No network. **Component:** `evaluate.<model>` (`evaluate.siglip2-pas`).
**Comes after:** check-disjoint (baseline) or train. **Feeds:** keep-best (metrics), analyze
(`analysis_request`), mine (`embeddings`).

## When to use

- **Baseline:** evaluate `@start` on proxy before round 1. The baseline is the first kept
  evaluation, and keep-best compares round 1 with it.
- **Every round:** evaluate the new train checkpoint on proxy, then run keep-best.
- **Once at the end:** evaluate the kept checkpoint with `--role benchmark`. A benchmark
  evaluation has no analysis request, and keep-best must never compare it.

## In KHAI

Step card (`skill.yaml`): `deft-evaluate`. Inputs: `checkpoint` and `dataset` (the frozen set of a
`snapshot` step). It has no settings.

- `evaluation` is the whole result. Later steps take it as it is, or a part of it:
  `${vars.best.checkpoint}` is the model that was scored. `metrics` is only the scores.
- The data set says which set is scored. The test set is scored under `final:` only. Score two models
  there: the best one, and the start model to compare it with.

## Input: the request (`options.request`, EvaluateRequest)

| Field | Required | Value |
|---|---|---|
| `schema_version` | yes | `1` |
| `checkpoint` | yes | Ref `model-checkpoint`: a start, train or kept checkpoint |
| `dataset` | yes | Ref `khai.dataset.v1` with the same role as `dataset_role` |
| `dataset_role` | yes | `proxy` (the loop) or `benchmark` (the end) |
| `scoring` | no | Task options, copied into `provenance.scoring` |

The Job stages the checkpoint, the bundle and every file in it (563 objects for a 560-image
proxy).

## Configuration

- **`payload.config`: the binding config** (`binding.json`). The keys that matter here:
  - `model.snapshot`: a Hugging Face folder in the container, for example
    `/khai/models/hf/google/siglip2-so400m-patch16-256/<revision>`. It is required, and the
    image default is null.
  - `evaluate`: `batch_size` 16, `num_workers` 8, `pas_ground_truth_mode` `paired_caption`.
  - `task_options.trace_depth` 5: how many ranked ids each measurement keeps. analyze needs at
    least 1.
  - `gap_options`: becomes `analysis_request.options`, for example `{vocab_dir}` for
    `astra_attribute`.
- **`payload.scoring`**, required: `{tolerance: {absolute, relative}, coco: {...},
  retrieval: {block_scores: 8388608}}`. deft.py fills in KHAI's defaults.
- **`options.task_profiles`** `["embedding.retrieval.v1"]` and `options.binding_digest`.
  Keep the same binding for every evaluation of a run, or keep-best refuses to compare them.
- There is no method to choose. The metrics come from the task: `khai-retrieval-cosine-map.v2`
  ranks gallery images by cosine similarity to each query caption. All three metrics are
  maximized, in [0, 1].

## Output: the result document (EvaluationResult)

| Field | Content |
|---|---|
| `metrics` | `{retrieval_map, recall_at_1, recall_at_5}`: the means over evaluable queries |
| `protocol` | `khai-retrieval-cosine-map.v2` |
| `predictions` | Ref `model-predictions`: a JSON list, one entry per row, in row order. A query row: `{sample_id, identity, evaluable: true, average_precision, recall_at_1, recall_at_5, margin, nearest_identity, top_ids, gt_ids}`. Other rows: `{sample_id, identity, evaluable: false}` |
| `embeddings` | Ref `model-embeddings`: `.npy` float32 `[rows, 1152]`, unit vectors, in row order |
| `analysis_request` | Proxy only: `{schema_version, task_profile, options (gap_options), context: {dataset_role, checkpoint, dataset (annotations.jsonl), predictions, embeddings, snapshot, protocol}}`. analyze reads this |
| `provenance` | `{binding_digest, checkpoint, dataset, dataset_role, sample_count, environment, log}` |
| `assets` | `[]` |

## Run it

```
python3 $DEFT evaluate --name baseline --checkpoint start                  # the baseline
python3 $DEFT evaluate --name round-1-eval --checkpoint round-1-train      # after a train
python3 $DEFT evaluate --name final-benchmark --checkpoint round-2-best --role benchmark
```

`--checkpoint` takes a `checkpoint`, train or keep-best step. Add `--detach` for a long
evaluation, then `deft.py wait <step>`.

Without deft.py: `examples/job.json` is the real baseline Job with its 563 inputs cut to 3. Run
it in the pytorch image with pinned GPUs (`--gpus '"device=0"' -e CUDA_VISIBLE_DEVICES=0`)
(`../deft/references/job-contract.md`).

## Errors

| Exit | Error | Cause |
|---|---|---|
| 2 | `invalid_arguments` | `scoring` is missing, or the request does not validate |
| 20 | `op_failed` | No CUDA ("CUDA is configured but unavailable"), `model.snapshot` is missing, the bundle's role differs from `dataset_role`, an empty dataset, a file that is not staged |
| 40 | (from `khai-op check`) | No GPU visible in the container |

## Real run (small PAS proxy: 2,240 rows, 560 images, one RTX PRO 4500)

| Step | retrieval_map | recall_at_1 | recall_at_5 | Job wall time |
|---|---|---|---|---|
| baseline (`@start`) | 0.5655 | 0.4742 | 0.7449 | 54.0 s |
| round 1 (one epoch on 5,906 mined rows) | 0.6309 | 0.5476 | 0.8034 | 59.0 s |

Examples: `examples/job.json` (shortened), `examples/result.json` (the baseline
EvaluationResult) and `examples/predictions.json` (the first rows of the predictions).
