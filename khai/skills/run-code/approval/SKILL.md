---
name: approval
metadata: {khai-guide: true}
description: >-
  Request a single operator decision before executing an exact target job.
---

# Review a target job

## Predefined workflows

Use `run_skill_workflow` for every step of a predefined run. Never submit a separate
review request or execute the same step directly. Check status with `request_id` alone.

- For `awaiting_approval`, show the target, profile, step and approval ID. Wait for
  operator review. Stop if the operator rejects the job.
- For `approved`, send the same `request_id` and current `approval_id`.
  One approval launches one step. Inspect `last_result` before advancing further.
- Only if status is `ready`, send `request_id` and `prepare: true` to request review
  of the next step.
- For `running`, `preparing` or `unknown`, check history and follow `recovery/SKILL.md`.
  Never repeat the submission. Stop on denial or failure.
- For `succeeded`, check the published results against the task criteria.

## Direct jobs

1. Use an available target and profile from `execution_environments`. Check its device
   and software against the workload. Read `artifacts/SKILL.md` before specifying files.
2. Call `exec_python` with `script` for Python or `exec_bash` with `script` for Bash
   or `argv` for a literal command. Include `target`, the selected `environment` where
   supported, `inputs`, `artifacts` and a timeout of 1–600 seconds (default 300).
   Omit `interpreter`, `approval_id`, `request_id` and `yield_ms` when requesting review.
3. A `pending` response means the program has not run. Give the operator the
   `approval_id`, `manifest_sha256`, target, profile, purpose, inputs, outputs and limit.
   Wait for an explicit decision through the operator interface. Never approve a job
   yourself. A chat response, session GPU grant or plan approval cannot authorize it.
4. After approval call `exec_bash` with just `approval_id` for a foreground launch.
   The worker uses the reviewed interpreter, including Python. For an explicit launch,
   send the identical reviewed arguments and `approval_id` to `exec_python` for Python
   or `exec_bash` for Bash or literal arguments. Omit `interpreter`.
   For a monitored job follow `processes/SKILL.md` and add `request_id` at launch.
   Choose one launch method.
5. Record job ID and exit status. Check cleanup and publication before using any output.
   The approval is single-use. Each new job or changed request needs fresh review,
   including tests of a previously published library.

Stop on rejection or expiry. Explain the blocked job. A resource conflict at dispatch
can consume approval. Follow `recovery/SKILL.md` on an uncertain outcome and never replay it.
