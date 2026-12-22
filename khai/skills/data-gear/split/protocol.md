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
formats agree on a sample definition and arrange a reviewed conversion first.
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
- `group_by` adds a field required on every row. Use `parent` to group by each
  image's containing folder. Omit this option to use the automatic grouping alone.

## Assignment

The driver joins samples transitively on identical primary or stereo image bytes,
shared assets and matching values of `identity`, `subject_id`, `patient_id`, `scene_id`,
`sequence_id`, `video_id` and `group_id`. Each grouping field present on any sample
must be a nonempty string or integer on every sample. For KHAI rows `group_id` is
reserved for the primary image SHA-256. Check that these fields represent independence
for this task. Byte-different near duplicates need an explicit group. Stop if the
task requires identities to overlap by design.

Counts use largest remainders, with a minimum of one sample in each split. The
driver assigns larger groups first and orders ties by a seeded digest of the stable
sample key. It seeks class balance for class folders and scalar KHAI labels or
category IDs. Multilabel boxes and masks do not receive stratification. Groups
override ratios. With fewer than three independent groups, stop and request more
data or a different user-approved evaluation protocol.

The private assignment manifest includes hashes of filtered annotations and must
fit within 128 MiB. Reuse the same published splits across candidate models.
