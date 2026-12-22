---
name: split
description: >-
  Split an unsplit collection of images and their labels into reproducible train, val
  and test folders. Keep duplicate images and related samples in one partition.
---

# Split a dataset

Confirm the layout, ratios, seed, grouping and intended use with the user. Propose
**80/10/10 by sample count, seed 42** unless the user specifies otherwise.
Preserve official partitions and temporal holdouts. Clarify what makes a sample
independent before splitting related frames, tiles or subjects.

Read `split/protocol.md` for supported layouts, limits and grouping rules. The
operation accepts flat images, class folders, paired labels or masks, KHAI
`annotations.jsonl` and COCO instances. It needs at least three independent groups.

## Input and execution

1. Load `run-code` and read its `artifacts/SKILL.md` and `approval/SKILL.md`. For a
   local folder, use the terminal's **a** option to share a target artifact. The CLI
   also accepts `/attach /absolute/path`. Verify the session artifact ID. A CPU text
   snapshot omits images. Never send a host path to the worker.
2. Use `execution_environments` to select a registered OpenShell target with Python
   3.10+ and enough space. Prefer CPU. Stop if the workflow or a suitable target is
   unavailable. Read `execution.yml` and `split/command.yml` before review.
3. Call `run_skill_workflow` once with a fresh request ID, the actual target,
   environment and dataset ID. For custom settings, include the optional
   `options` object from `split/protocol.md` in this initial request. If the site
   uses `script-inputs.json`, choose a fresh `request_id` from the session's
   `publish` grant. Ask the operator for the allowed name when needed.

   ```json
   {"workflow":"data-gear","request_id":"split-01","target":"cpu-export","environment":"export","inputs":{"dataset":"<SHA-256 of the dataset tar>"}}
   ```

4. Show the operator the approval ID, target, profile, input, settings and intended
   publication. Wait for approval of that exact job. Advance with only the same
   `request_id` and `approval_id`. Query status with `request_id` alone.
   Never submit the step directly or approve it yourself.

## Check and deliver

The worker returns one private `split.json`. The gateway uses the assignments and
original artifact to publish all three folders atomically under a new `data_root`.
Keep assignments private. There are no output archives to retrieve.

On success, read the top-level fields in the workflow result or status. Report
`data_root`, each absolute path from `split_paths`, its actual sample count from
`counts`, and any `warnings`. Explain deviations from the requested ratios.

| Result key | Folder | Intended use |
| --- | --- | --- |
| `train` | `training/` | Training |
| `val` | `proxy/` | Validation and tuning |
| `test` | `benchmark/` | Held-out evaluation only |

When `managed_cv` is true, the dataset is in the local CV data store. After checking
the model's required format, use `data_root` or explicit role paths. Otherwise
tell the user the paths are in a private, persistent directory on the gateway
host for local experiments only. A split supplies no separate DEFT mining pool.

On malformed data, ambiguous layout, empty roles or insufficient independent groups,
stop and explain the verified reason. If only a generic failure is visible, ask the
operator to check job history before diagnosing the input. Never silently drop labels,
duplicate examples or weaken grouping. If publication is unconfirmed, do not claim
paths or replay the request. Follow `run-code` recovery and inspect history.
