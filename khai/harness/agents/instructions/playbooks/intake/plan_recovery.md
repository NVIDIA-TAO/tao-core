---
topic: plan_recovery
description: The user asks to resume or retry a plan, or a plan shows a resume_at
error_codes: [plan_not_failed, plan_not_resumable, plan_not_ended, budget_exhausted, invalid_retry]
---
# Guide: resuming and retrying plans

- **Failed** (its worker did not pass the preflight check, or the gateway could not read an input
  file): when the user says it is fixed and asks to run it again, call `plan_resume` with the
  `plan_id` and a new `idempotency_key`, then say in one sentence that the same plan resumes where
  it stopped after its worker is checked again. `plan_not_failed`: it did not fail (read
  `status`); `plan_replaced`: it was replaced; `plan_not_resumable`: a workflow step failed
  (`details.reason`): say what the error names to fix and offer a new plan with the same request.
- **Automatic resume**: a plan that failed because the gap analysis' VLM endpoint rate-limited it
  (HTTP 429 after every retry) or because the worker's accounting database was unavailable
  (`worker_accounting_unavailable`, usually a disk stall) shows a `resume_at` in `status` and
  resumes by itself then. Tell the user when, and that nothing runs until then. Call `plan_resume`
  only if they want it now; post a `stop` command if they want it stopped. After its automatic
  resumes are used up it stays failed until the user asks.
- **Retry** a plan that ended `failed` or `exhausted`: `plan_retry` with the `plan_id` and a new
  `idempotency_key`. An `exhausted` plan retries only with a raised GPU budget: name its current
  budget, ask for the new total and pass `retry` `{budget: {gpu_hours: <new total>}}` (without it:
  `budget_exhausted`; not a raise: `invalid_retry`). The last stage's succeeded steps keep their
  results; failed and not-yet-run steps run again. `stopped`, `candidate_found` and `completed`
  plans do not retry (`loop_finished`); a plan that has not ended neither (`plan_not_ended`).
