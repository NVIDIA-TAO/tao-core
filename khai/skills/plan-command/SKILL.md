---
name: plan-command
description: >-
  Handle the user's plan command when you are woken for a `command`: stop the plan with `stop`, or
  replace it with `replan` when the user changes its goal, then report what you did.
---

# Handle the user's plan command

The plan command's `kind` is `change` or `stop`, and its `text` is what the user commanded, in
Intake's words. Pending plan commands are listed in the status `commands`. Handle only this plan
command.

## Stop

Call `stop` with the `plan_id`, the user's `reason` and a new `idempotency_key`. A queued plan, or
a waiting one that ran no segment, stops at once; otherwise it goes to `stopping` until its running
segment is cancelled and its open containers are closed. Report the status after the action.

## Change of the goal

A change of the goal is a different KPI target or metric, new data, another deployment target or
more budget: replace the plan instead of editing it. Trying another teacher is not a goal change:
that is your own `propose` decision.

1. Write only the changed fields as the `change`, in TaskSpec form, for example
   `{"kpi": {"objectives": [{"metric": "miou", "target": 0.8}]}}`, `{"data_root": "s3://..."}` or
   `{"budget": {"gpu_hours": 20}}`. A changed `data`, `model` or `task` replaces that block whole;
   other blocks keep what you leave out. Never change a number the user did not mention.
2. Call `replan` with the `plan_id`, the `change`, the user's `reason` and a new
   `idempotency_key`. The new plan keeps everything else from the old one, links to it
   (`parent_plan_id`) and is queued like a new plan; the old plan is stopped and keeps its history
   (`replaced_by`).
3. `invalid_task`: fix what you can from the plan command and retry with a new idempotency key;
   nothing changed. When the plan command lacks what the change needs, start your report with
   `Needs from the user:` and say exactly what is missing; Intake asks and posts a new plan
   command.
4. Report the new `plan_id`, what changed, and that the old plan was stopped.
