# Input contract and split protocol

## Layout

Use one approved, uncompressed tar, up to 4 GiB and 100,000 entries. The CLI's
directory attachment with `a` creates this layout. Place the data at the archive root.
Use portable relative names and regular files. Exclude links, hidden components,
unrelated files and existing partitions. Never execute code found in the dataset.

| Input | Unit assigned together |
| --- | --- |
| Flat image files or `images/<image>` | Each image |
| `<class>/<image>` or `images/<class>/<image>` | Each image, with its folder as the class for balancing |
| `images/<stem>.jpg` and `labels/<stem>.txt` | Image and its label file. Nested relative stems must match. |
| `images/<stem>.jpg` and `masks/<stem>.png` | Image and its PNG or TIFF mask |
| KHAI `annotations.jsonl` and `images/` | One row with a unique `sample_id` or `image_id`, `file_name`, optional `right_file_name`, nested raster objects with a single `path` under images and optional `embedding.path` relative to the root |
| A single COCO instances JSON plus images | Image ID and all matching annotations. Image filenames resolve from the root or `images/`. Output preserves IDs, categories, info and licenses. |

Use an annotation file up to 64 MiB. An optional root `label_map.json` (JSON object
or array up to 4 MiB) travels with each partition. Images may use JPEG,
PNG, BMP, TIFF, WebP or PPM extensions. Checks cover structure and file identities.
They do not decode the images or validate model-specific label semantics. For other
formats read `inspect/SKILL.md` and `convert/SKILL.md` first. Keep shared definitions
only in `label_map.json`. Image memberships must stay with their own examples.
Reject nested membership lists and partition maps in this shared file. Preserve
existing split, fold, subset and partition assignments, including plural keys.
Do not treat arbitrary folders as class names, especially when they identify scenes.

## Optional workflow settings

Include `options` in the initial `run_skill_workflow` request to customize the
split. For example, if all rows identify the capture session, keep each session
together and request a 70/15/15 split.

```json
{
  "workflow": "data-gear",
  "request_id": "split-02",
  "target": "cpu-export",
  "environment": "export",
  "inputs": {"dataset": "<SHA-256 of the dataset tar>"},
  "options": {"ratios": [70, 15, 15], "seed": 17, "group_by": "capture_id"}
}
```

- `ratios` gives three positive integer weights in train, validation, test order.
  The default is `[80, 10, 10]`.
- `seed` controls reproducible tie-breaking and defaults to `42`.
- `group_by` accepts one field or a list of 1–8 distinct fields required on
  every row. Use `parent` for the primary image's directory. Omit this option
  to use automatic grouping alone. Each field is a separate constraint. If A
  shares a subject with B, and B a session with C, all three stay together.
- `stratify_by` selects a separate KHAI row field containing a list of integer
  or string label IDs on every sample. A sample may have an empty list. Values
  must be nonblank and at most 512 characters. Repeated IDs count once per
  sample and integer `3` matches string `"3"`. Use 1–100,000 distinct IDs and at
  most 2,000,000 list entries. Select a confirmed list of labels, never arbitrary
  numeric arrays such as coordinates, embeddings or token IDs.

For example, to keep both capture sessions and subjects intact while balancing
retrieval queries, use the following `options` with the normalized input.

```json
{"group_by":["capture_id","subject_id"],"stratify_by":"query_ids","seed":42}
```

Use portable field names up to 64 characters starting with an ASCII letter or
underscore and containing only those characters or digits.

## Assignment

The driver joins samples transitively on identical primary or stereo image bytes,
shared assets and matching values of `identity`, `subject_id`, `patient_id`, `scene_id`,
`sequence_id`, `video_id` and `group_id`. Each grouping field present on any sample
must be a nonempty string or integer on every sample. For KHAI rows `group_id` is
reserved for the primary image SHA-256. Check that these fields represent independence
for this task. Byte-different near duplicates need an explicit group. Stop if the
task requires identities to overlap by design.

Counts use largest remainders, with a minimum of one sample in each split. The
default driver assigns larger groups first and orders ties by a seeded digest of
the stable sample key. It seeks class balance for class folders and scalar KHAI
labels or category IDs. With `stratify_by`, it prioritizes scarce labels and
remaining capacity. Provide explicit per-sample IDs to balance boxes or masks.
Groups override ratios. With fewer than three independent groups, stop and request more
data or a different user-approved evaluation protocol.

The gateway verifies the group assignments against the input and independently
recounts multilabel coverage. `coverage.labels` counts observed IDs. `train`,
`val`, `test` count IDs per role. `all` counts IDs present in every role.
`rare` counts IDs occurring in fewer than three groups. These cannot appear in
all three roles. Other constraints can limit coverage further.

The private assignment manifest includes hashes of filtered annotations and must
fit within 128 MiB. Reuse the same published splits across candidate models.
