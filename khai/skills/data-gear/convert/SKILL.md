---
name: convert
metadata: {khai-guide: true}
description: >-
  Normalize image metadata to KHAI rows for evaluation or splitting. Preserve every
  image, label association and grouping field across model and task formats.
---

# Convert an image dataset

Read `inspect/SKILL.md` first. Use the same mounted source. Confirm the
sample definition, metadata interpretation, independent groups and treatment
of missing labels. Preserve official partitions and held-out benchmarks.

## Supported layouts

The helper accepts one metadata file and images.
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

## Convert and verify

Use `exec_bash` with a fresh destination under the writable `derived` directory.

```bash
python3 -EsSB work/data-gear/dataset.py convert --input /datasets/source --output /site/derived/converted
```

Check that `dataset_sha256` matches inspection. Verify counts, exceptions
and label associations. Review the private `conversion.json` beside the
`normalized/` folder when needed. Inspect the returned `data_root` and check
its digest against `normalized_sha256`. Stop on unresolved exceptions or
lost associations.

## Other layouts

Agree on the mapping before using `exec_python` for a custom conversion.
See `split/protocol.md` for limits and the row contract. Preserve stereo
images, masks and related assets. Keep per-image metadata out of shared maps.
Never execute source files or follow links. Write a new copy under `derived`
and verify it against the source. Model loaders may require additional fields.

## Handoff

For evaluation alone, keep all images and relevance links together. Check
the model guide for compatibility. For a requested split, read `split/SKILL.md`
and pass the verified `data_root` as the next input. Do not start training.
