---
name: deft-data
description: Prepare the data for a DEFT run with three dataset ops in the data_services image. probe checks a dataset folder, snapshot freezes it into a content-addressed khai.dataset.v1 bundle for its role (proxy, mining_pool, benchmark, training), and check_disjoint proves that the roles share no sample and no image. Use before a DEFT run's baseline, when adding or replacing a dataset, when a folder will not snapshot, or when mine or train fail with role_overlap. Part of the deft skill set, whose master skill is deft.
---

# deft-data: probe, snapshot, check_disjoint

**Container:** data_services (`ghcr.io/nvidia-tao/khai-data-services`). No GPU, no network.
**Runs as:** dataset services. The Job has no `options.component`, and the service reads
`options` directly. **Comes before:** the baseline evaluate.

## When to use

- Once per role before the loop: `proxy` and `mining_pool` are required. Add `benchmark` so that
  mine checks it stays apart from the pool and the proxy (its Job fails on any overlap) and you
  can score the benchmark at the end.
- Again after a dataset folder changes. A snapshot is frozen by content, so a changed folder
  needs a new snapshot (`--force`), and then check-disjoint again.
- When mine or train fail with `role_overlap`, or a Job cannot find a dataset file.

## In KHAI

Step cards (`skill.yaml`): `deft-data/snapshot` and `deft-data/check_disjoint`. There is none for probe.

- One `snapshot` step for each folder of the plan that the file needs: `folder: ${plan.data.<role>}` with
  `role: <role>`. It hands on `dataset`. Later steps read that, never the folder.
- One `check_disjoint` step over all of them. KHAI refuses a file that mines, trains or makes a small copy
  without it, and a plan with a test set always has the test set in it.

## Inputs: the folder

`<folder>/annotations.jsonl` plus `<folder>/images/<file_name>` for every row, under the data
root. The row format comes from the model: `retrieval.identities` for siglip2-pas, which needs
`sample_id`, `file_name` and `identity`. See `../deft/references/data-contract.md`.

## The three ops

### probe: is the folder usable?

| Option | Value |
|---|---|
| `uri` | The folder in the container, e.g. `/khai/data/pas/proxy` |
| `datasets.image_extensions` | A decision value: `[".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]` |

Result: `{uri, reachable, size_bytes, file_count, image_count, sample_count, format, listing,
issues[{code, message}]}`. `format` is `khai` for an `annotations.jsonl` folder. `listing` is a
digest of the folder's file list. Issues are data, not failures: `unreachable` (the path is
missing), `no_images`, `probe_on_target` (a remote URI), `user_staging_required`.

### snapshot: freeze the folder

| Option | Value |
|---|---|
| `location` | The folder in the container |
| `role` | `proxy`, `mining_pool`, `benchmark`, `training` or `calibration` (aliases such as `pool` and `val` are accepted) |
| `format` | The model's data format (`binding.json` `data_format`), e.g. `retrieval.identities` |

Result: `{dataset: Ref khai.dataset.v1, profile: {role, format, sample_count, image_count,
classes, embedding_count, embedding_spaces}}`. Every file becomes an object in
`outputs/objects/`. Errors: "Dataset requires annotations.jsonl", "Unknown dataset format", and a
path that is not canonical.

### check_disjoint: do the roles overlap?

| Option | Value |
|---|---|
| `datasets` | `{role: Ref khai.dataset.v1}` for every staged role |
| `format` | The data format, or null |

Only the bundles and their manifests need staging, not the images. Result:
`{<role>: profile}`. Errors: `role_overlap` (details list the overlapping `samples`, `images` and
`examples` per pair of roles), `incompatible_dataset` (formats differ), and `dataset` (a bundle
does not index). Fix the folders, snapshot again, and check again.

## Run it

```
python3 $DEFT data --role proxy --path pas/proxy               # steps data-proxy-probe and data-proxy
python3 $DEFT data --role mining_pool --path pas/mining        # steps data-mining-pool-probe and data-mining-pool
python3 $DEFT data --role benchmark --path pas/benchmark
python3 $DEFT check-disjoint --name disjoint                   # over every snapshotted role
```

- `--path` is relative to the data root given to `init`, or absolute under it.
- `data` stops after probe if the folder is unreachable or has no images. `--force` snapshots a
  role again.
- Later steps find a role by name: `results/data-<role>.json`, with `_` written as `-`.

Without deft.py, write the Job yourself. `examples/probe.job.json` is a complete probe Job.
Run it in the data_services image with the `docker run` line in
`../deft/references/job-contract.md`, then use `snapshot` and `check_disjoint` with the options
above.

## Real run (small PAS set, `examples/`)

| Step | Result | Job wall time (container start adds a few seconds) |
|---|---|---|
| probe proxy | 561 files, 560 images, 2,240 samples, format `khai` | 0.1 s |
| snapshot proxy | 2,240 samples, 560 images | 1.0 s |
| snapshot mining_pool | 19,766 samples, 12,208 images | 25.7 s |
| snapshot benchmark | 3,924 samples, 981 images | 2.1 s |
| check_disjoint | passed over 3 roles (6 inputs: bundles and manifests) | 0.8 s |

Examples: `examples/probe.job.json` (a complete probe Job), `examples/probe.result.json`,
`examples/snapshot.job.json`, `examples/snapshot.result.json`, `examples/bundle.json` (the proxy
bundle, shortened), `examples/check-disjoint.job.json`, `examples/check-disjoint.result.json`.
