# DEFT data contract

This page covers what the ops pass to each other: references, the dataset roles, the folder you
prepare, the snapshot bundle, and the artifacts that evaluate, mine, generate and train
produce. Sources (tao-core `khai/`): `core/cv/vocab.py` (roles, schemas), `op/datasets.py`
(bundle checks), `core/cv/schema/components.py` (requests and results),
`core/cv/catalog/tasks/embedding/retrieval.yaml` (the retrieval row format).

## References

Ops never pass file paths to each other. They pass references:

```json
{"uri": "file:///khai/jobs/cas/<sha256>", "sha256": "<64 hex>", "schema": "khai.dataset.v1"}
```

The object is the file whose sha256 that is. `uri` is only a hint: the worker reads
`<inputs>/<sha256>`. These schemas appear in DEFT:

| Schema | What it is |
|---|---|
| `khai.dataset.v1` | A dataset snapshot bundle (below) |
| `dataset-file` | One file of a dataset: `annotations.jsonl`, an image, an embedding |
| `model-checkpoint` | Model weights (siglip2-pas: Hugging Face `model.safetensors`, about 4.5 GB) |
| `model-training-state` | `resume.ckpt` from train (about 4.9 GB) |
| `model-predictions` | evaluate: a JSON list, one measurement per dataset row, in row order |
| `model-embeddings` | evaluate: a `.npy` float32 array `[rows, dim]`, unit vectors, in row order (siglip2-pas: dim 1152) |
| `training-samples.jsonl` | A selection's exact pool rows, in `sample_ids` order |
| `json.v1` | A JSON document: gap report, root-cause ledger, mining selection, training log |
| `khai.result.v1` | A result document |
| `model-operation.log`, `execution-environment.v1` | A Job's log and its runtime description |

## Roles

| Role | Aliases | Used by | Rule |
|---|---|---|---|
| `proxy` | `validation`, `val`, `proxy_kpi` | evaluate (every round), train validation, mine seeds | The KPI and keep-best are measured here |
| `mining_pool` | `mining`, `pool` | mine (rows to select), train (`pool`) | Real, annotated rows. Mine selects from it |
| `benchmark` | `test` | mine `heldout` only, and one final evaluate | Never trained on or compared in the loop |
| `training` | `train` | train with a fixed set (not DEFT). Generate's output bundle has this role | |
| `calibration` | `calib` | Model Gear quantize | |

Before mine or train, `check_disjoint` must pass over every staged role. No two roles may share
a `sample_id`, or an image with the same content (sha256).

## The dataset folder you prepare

```
<folder>/annotations.jsonl          one JSON row per sample
<folder>/images/<file_name>         every image a row names
<folder>/label_map.json             optional (class names for detection formats)
```

`snapshot` copies `annotations.jsonl` and every file a row names into the object store. It
also copies any per-row embedding file (`embedding: {path}`). Files that no row names are left
out. The folder must sit under the data root, and the containers see it as
`/khai/data/<path>`.

### `retrieval.identities` rows (siglip2-pas)

Required: `sample_id` (unique within the folder), `file_name` (relative to `images/`) and
`identity` (rows with the same identity show the same person). Optional: `role`
(`query`, `gallery` or `both`). A query row's caption searches the gallery images.

The PAS rows also carry these fields: `caption`, `query_type` (`easy`, `medium` or `hard`),
`dataset`, `person_id`, `image_attr_values` and `text_attr_values` (one id per vocab
attribute; -1 means the text says nothing), `image_accessory_ids` and `text_accessory_ids`.

```json
{"sample_id": "val-query-18", "file_name": "images/SOURCE/0001/0001_c1.jpg", "identity": "0001_SOURCE",
 "caption": "white t-shirt and brown shorts", "query_type": "easy", "dataset": "SOURCE",
 "image_attr_values": [13, 9, 4, 6, 6, 7, 1], "text_attr_values": [13, 9, 4, 6, -1, -1, -1],
 "image_accessory_ids": [], "text_accessory_ids": [], "role": "query"}
```

Other formats exist (`detection.coco-boxes`, `grounding.boxes`, `instance.coco-masks`,
`panoptic.segments`, `semantic.class-mask`, `depth.raster`, `stereo.disparity`, `mgd.referring`).
siglip2-pas uses `retrieval.identities`: `binding.json` `data_format` names the model's format.

### The PAS vocab folder

The gap analyses `astra_attribute`, `astra_discover` and `deterministic_v2`, and SDG, read attribute names from a vocab folder. It is not a role:
the binding config gives it as `gap_options.vocab_dir`, and the synthetic params give it as
`vocab_dir`, both as paths in the container.

- `attribute_vocab.json`: `{attributes, value_to_id, id_to_value, notes}`. The attributes are
  top outer color, top outer type, bottom color, bottom type, shoe color, shoe type and viewpoint.
- `accessory_vocab.json`: `{id_to_value, ...}`.

## The snapshot bundle (`khai.dataset.v1`)

```json
{"schema_version": 1, "role": "proxy", "format": "retrieval.identities", "manifest": "annotations.jsonl",
 "files": {"annotations.jsonl": {"uri": "...", "sha256": "...", "schema": "dataset-file"},
           "images/images/SOURCE/0001/0001_c1.jpg": {"uri": "...", "sha256": "...", "schema": "dataset-file"}}}
```

Every image is keyed `images/<file_name>`. The worker checks a bundle when it opens it: the role
and format must match what the op expects, ids must be unique and not empty, every image a row
names must be listed, and no path may leave the bundle.

## What the ops hand on

| Producer | Document (`results/<step>.json`) | Read by |
|---|---|---|
| snapshot | `{dataset: Ref khai.dataset.v1, profile: {role, format, sample_count, image_count, classes, embedding_count, embedding_spaces}}` | every op, through the bundle reference |
| evaluate | EvaluationResult `{metrics, protocol, predictions, embeddings, analysis_request, provenance, assets}` | keep-best (metrics), analyze (`analysis_request`), mine (`embeddings`) |
| analyze | GapAnalysis `{failures[], gap_report, ranking_policy, provenance: {report, ledger?, verdicts_detailed?}}` | route, mine (`provenance.report`), next analyze (`provenance.ledger`) |
| route | RoutingResult `{status, decisions[], choice: {actions, share, reason, causes[], ledger}}` | mine and generate (`routing`) |
| mine | Selection `{count, sample_ids, pool, training_manifest, provenance}` | accumulate, then train |
| accumulate | Selection: the earlier selection plus the new one, with `provenance.iterations` | train (`selection`), next mine (`exclude`), next analyze (`pool_used`) |
| generate | GenerateResult `{count, sample_ids, dataset: Ref khai.dataset.v1 (role training) or null, provenance}` | every later train (`generated`) |
| train | TrainResult `{checkpoint, trained_sample_ids, provenance, artifacts: {training.json, resume.ckpt}}` | evaluate (`checkpoint`) |
| keep-best | `{accepted, checkpoint, evaluation}` | the next round (the kept checkpoint and evaluation) |

A selection's `training_manifest` holds the pool rows unchanged. Accumulating joins the lists,
and it refuses a different pool or a sample selected twice. A generated dataset's rows are
ordinary `retrieval.identities` rows. Their `sample_id` and file names carry the namespace
(`sdg-<namespace>/...`), so two generate steps must never share a namespace.
