---
name: convert
description: >-
  Normalize image metadata to KHAI rows for evaluation or splitting. Preserve every
  image, label association and grouping field across model and task formats.
---

# Convert an image dataset

Read `inspect/SKILL.md` first. Use the same consented source ID. Confirm the
sample definition, metadata interpretation, independent groups and treatment
of missing labels. Preserve official partitions and held-out benchmarks.

## Installed converter

Read `convert/command.yml`. The worker accepts one metadata file and images.
It normalizes the following structures without invoking a model.

- A JSON array, JSON Lines, CSV or TSV table with one row per image. Exactly one
  of `file_name`, `filename`, `image`, `image_path` or `path` names the image.
  References resolve by exact path, path relative to `images/` or unique stem.
  It retains columns, uses `sample_id` or `image_id` when present, otherwise the
  relative filename. CSV and TSV fields remain strings. Do not infer lists from text.
- A grouped JSON index of category → label → `{"image_ids":[...],"captions":[...],"count":N}`.
  Only `image_ids` is required. Each image gets deduplicated `labels` and
  `label_refs` triples holding label ID, original position and reference.
  Shared label definitions and captions go in `label_map.json`. Auxiliary
  image-to-scalar maps stay with the corresponding rows in `attributes`. Complete
  maps with portable, non-reserved names also become row fields for grouping.
  The private report records which labels had counts, unmatched attributes and
  inconsistent counts. Actual references take precedence. Unlabeled images retain
  empty lists. Check `empty_labels` for definitions with no positive examples.
  Missing or ambiguous label references stop the job.

When a filename starts with an underscore-delimited UUID, the converter offers
`uuid_prefix` as a candidate group. Other filenames share `unknown`. Check
`unknown_uuid_prefix` and confirm this convention before selecting the field.
Do not use it as evidence of subject identity.

Request `run_skill_workflow` on a registered Python 3.10+ CPU environment.
Use a fresh request ID and substitute the actual target and input.

```json
{"workflow":"data-gear/convert","request_id":"convert-01","target":"cpu-export","environment":"export","inputs":{"dataset":"<original folder artifact ID>"}}
```

Follow the same operator review and status procedure as inspection. Check
`state=succeeded`, `last_result.outputs.report` and `last_result.outputs.dataset`.
Compare the conversion preview's `dataset_sha256` with the original ID and
`normalized_sha256` with that dataset output. Verify counts and exceptions
against inspection. Report inconsistencies. Stop on unconfirmed conversion,
unresolved exceptions or lost associations.

## Other layouts

For a different schema, agree on the mapping first. Use a reviewed
`exec_python` target job under `run-code` with the original artifact bound
to `dataset.tar`. Never run code in the dataset or extract untrusted paths.
Read regular members only. Reject duplicates, conflicting paths, existing role
assignments and missing assets. Produce a fresh internal `normalized.tar` and
a private `conversion.json` with input/output digests, counts and exceptions.
Use `split/protocol.md` for limits and the row contract. Keep stereo images,
masks and other companions attached. Keep per-image metadata out of shared maps.
Check the converted artifact with `inspect/SKILL.md` and verify associations
against the source before proceeding. A model-specific loader can require
additional fields.

## Handoff

- For evaluation only, keep all samples and relevance links together. Check
  the model guide and bind the verified dataset artifact to the evaluation job.
- For a requested split, read `split/SKILL.md` and use the **verified converted
  artifact ID** as `inputs.dataset` in a fresh split request. Return the published
  directories to the user.

The tar is internal. Do not attach a gateway path, start training or treat
conversion as proof of model compatibility.
