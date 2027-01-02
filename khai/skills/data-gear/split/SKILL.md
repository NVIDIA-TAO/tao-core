---
name: split
metadata: {khai-guide: true}
description: >-
  Split an unsplit collection of images and their labels into reproducible train, val
  and test folders. Keep duplicate images and related samples in one partition.
---

# Split a dataset

For unfamiliar layouts or uncertain group fields, read `inspect/SKILL.md` first.
When conversion is necessary, follow `convert/SKILL.md`. Use its verified `data_root`
and retain the original dataset digest in the experiment record.

Confirm the layout, ratios, seed, grouping, label balance and intended use with the user. Propose
**80/10/10 by sample count, seed 42** unless the user specifies otherwise.
Preserve official partitions and temporal holdouts. Clarify what makes a sample
independent before splitting related frames, tiles or subjects. When several
constraints apply, choose all of them. For a list of class or query IDs on each
row, propose `--stratify-by` and explain that groups take priority over label balance.

Read `split/protocol.md` for supported layouts, limits and grouping rules. The
operation accepts flat images, class folders, paired labels or masks, KHAI
`annotations.jsonl` and COCO instances. It needs at least three independent groups.

## Run in Intake

Use `exec_bash` with a fresh destination under the writable `derived` directory.
Substitute the verified source folder and settings. Add grouping and balancing
arguments from `split/protocol.md` when needed.

```bash
python3 -EsSB work/data-gear/dataset.py split --input /datasets/source \
  --output /site/derived/experiment-01 --ratios 80 10 10 --seed 42
```

The helper stages all three folders beside the destination, then publishes
them together without replacing an existing directory. It keeps the source
unchanged. Keep the detailed assignments in `split.json` private.

## Check and deliver

On success, compare `dataset_sha256` with the input digest when available.
Report `data_root`, each absolute path from `split_paths`, its actual sample count from
`counts`, and any `warnings`. Explain deviations from the requested ratios.
If `coverage` is present, also report observed labels, counts by role, how many
are present in all roles and how many have fewer than three independent groups.
Mention empty labels from inspection separately. A query without positives cannot
be scored in that role. Never relax grouping to increase coverage.

| Result key | Folder | Intended use |
| --- | --- | --- |
| `train` | `training/` | Training |
| `val` | `proxy/` | Validation and tuning |
| `test` | `benchmark/` | Held-out evaluation only |

Use the returned paths in a later plan only after checking the model's
required format. This split supplies no separate DEFT mining pool.

On failure, explain the verified reason. Never silently drop labels, duplicate
examples or weaken grouping. After an interruption, check for a complete
destination and its report before claiming success or retrying.
