---
name: next-teacher
description: >-
  Propose the next teacher when your decision is Next teacher: pick an untried teacher from
  `catalog`, draft its gears, check them with `revision_validate`, then call `propose`.
---

# Propose the next teacher

1. Pick a teacher that has not been tried, from `catalog` (with the `task_profile`): a row's `id`
   is the binding to use: one per built-in model, with its model id. The catalog lists the teachers
   in the order they are tried: take the first untried row unless the evidence says another fits
   better, and say why in the reason. Check `model` (`model_id`) for its `config` and
   `config_schema`.
2. Draft only what may change in the next revision's gears, as `gears`:

   ```json
   {"model": {"model_id": "<id>"},
    "data_gear": {"iterations": 2, "config": {}},
    "budget": {"gpu_hours": 4}}
   ```

   `data_gear` and `budget` are optional. `budget.wall_clock_s` is the teacher's loop time (its
   loop starts no new round after it); left out, the site's per-teacher time applies. `data_gear`
   changes the plan workflow's settings (the gears' `data_gear`; `iterations`, `epochs`, ...) and
   `config` overrides the binding's configuration. `model.checkpoint` is optional: an artifact
   reference (`{uri, sha256, schema}`) to start from instead of the binding's checkpoint. The
   workflow, datasets, KPI, deployment and methods always come from the plan. Add
   `data_gear.epochs` only if `model` says `supports_epochs`.
3. Call `revision_validate` with the `plan_id` and the `gears`, and fix every issue it lists.
4. Call `propose` with the `plan_id`, a new `idempotency_key` and the `proposal`
   `{"judgment": ..., "gears": <the draft>, "reason": "<one sentence>"}`. Phrase the reason the way
   the decision table in your instructions reads, e.g. "accuracy not met, find new teacher".
