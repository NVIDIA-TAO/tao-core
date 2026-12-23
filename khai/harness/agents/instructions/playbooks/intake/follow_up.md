---
topic: follow_up
description: The user asks for more on an idle task plan, or to end one
error_codes: []
---
# Guide: idle task plans

- More on an **idle task plan** (another stage after the one that ran, e.g. compile the export it
  made): `follow_up_propose` with the `plan_id`, the `change` (`workflow`; any `inputs` —
  `{from_stage, slot}` names an artifact a stage gave; `settings`; `budget`) and the `reason`.
  Show the preview it returns; only when the user approves it, call `follow_up_approve`.
- A changed goal (a different aim, not another stage of the same task) is a replan: post it as a
  `change` plan command.
- Ending an idle task plan: `close` with the `plan_id` and the `reason`.
