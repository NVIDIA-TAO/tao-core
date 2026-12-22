---
name: inspect
description: >-
  Establish the input contract, model identity and eligible targets before optimization.
---

# Inspect the model and workload

1. Identify the model format, graph revision, weights and associated configuration by
   session artifact ID. Inspect input names, shapes, ranges, dtypes, layout, preprocessing
   and output semantics. Include every input of a multi-input model.
2. Find the reference implementation, scorer and representative examples. For a granted
   project, use `list_files`, `search_files` and `read_file` where available. Read
   `compare/SKILL.md` from `run-code` for static analysis with `exec_python`. For
   artifact-only workloads use a reviewed inspection job. Never import untrusted code.
3. Confirm metric direction, quality thresholds, performance objective, batch size,
   requested devices and budget. Resolve ambiguous semantics before scoring. Without
   labels or an evaluator, limit claims to observed numerical agreement and timing.
4. Record target ID, architecture, GPU, device memory, image, profile and required tools
   from `execution_environments`. If `readiness` is `unknown`, use `refresh: true` with
   the selected target and profile as described in `run-code`'s `environments/SKILL.md`.
   Check each compiler and runtime dependency even when the target is ready.
5. Produce a record of compatible inputs and targets. Use a CPU target for graph inspection
   where appropriate. Report missing artifacts, absent devices and incompatible profiles
   separately. Continue on other requested devices when independent.
