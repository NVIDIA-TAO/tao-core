# Evidence for a device comparison

Keep one record per target and candidate, including the control. Use small reports and
published artifact IDs for long outputs. Use this checklist to prepare the report.

| Record | Include |
| --- | --- |
| Request | Objective and direction, thresholds, total device seconds and candidate limits |
| Identity | Target, worker, profile, image, architecture, GPU identity, runtime and tools |
| Inputs | Model, weights, code and data IDs, preprocessing, shapes, types and evaluator |
| Change | Parent and control IDs, hypothesis, actual settings, build flags and dependencies |
| Correctness | Per-output errors, metric values and deltas, coverage, thresholds and decision |
| Performance | Batch, concurrency, warmup, repetitions, timing scope and units, distribution, memory and uncertainty |
| Execution | Workflow request ID if used, job IDs, cleanup, published hashes and cost |
| Decision | Keep or reject, reason, remaining budget, missing tests, reproduction and rollback |

Use one row per device in the final summary. Put the control and best verified candidate
side by side. Distinguish unmeasured values from measured zeroes. Report each blocked target
with its missing prerequisite, including any job that needs operator reconciliation.
