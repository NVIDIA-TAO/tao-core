---
name: plan-command
description: >-
  Handle the user's plan command when you are woken for a `command`: stop the plan with `stop`, or
  replace it with `replan` when the user changes its goal, then report what you did.
---

# Handle the user's plan command

The plan supervisor is woken with `instruction: "command"` when the user told Intake to change or stop
a plan. Intake posted the request with `plan_command`; the plan supervisor handles it with `stop` or
`replan`. It never talks to the user: its report goes to the user through Intake.

The plan command's `kind` is `change` or `stop`, and its `text` is what the user commanded, in Intake's
words. Pending plan commands are listed in the status `commands`. Handle only this plan command, even
when a decision is also due: the decision is handled after, on its own wake-up.

## Procedure

1. Call `status` with the `plan_id`. Note the plan's `status` and whether a segment or a stage runs.
2. Read `command.kind` and `command.text`.
   - `stop`: go to [Stop](#stop).
   - `change`: decide whether it is a change of the goal ([Change of the goal](#change-of-the-goal)) or
     something else (see [What is not a goal change](#what-is-not-a-goal-change)).
3. Use a new `idempotency_key` for each call. Reuse a key only to retry the identical call.
4. Report what you did, or why you could not.

## Stop

Call `stop` with the `plan_id`, the user's `reason` and a new `idempotency_key`.

| The plan was | After `stop` |
| --- | --- |
| `queued` | `stopped` at once |
| waiting for you, with no segment run | `stopped` at once |
| `running`, or waiting for you after it ran segments | `stopping`, until its running segment is cancelled and its open containers are closed |
| failed, waiting for an automatic resume | its automatic resume is cancelled: `stopping` when it ran segments, else `stopped` |
| ended | refused: `loop_finished`; a `stop` has nothing to do |

Report the status after the action.

```json
{"plan_id": "<plan id>", "reason": "The user asked to stop the plan", "idempotency_key": "<new key>"}
```

## Change of the goal

A change of the goal is a different KPI target or metric, new data, another deployment target or more
budget: replace the plan instead of editing it.

1. **Write only the changed fields as the `change`, in TaskSpec form.** For example
   `{"kpi": {"objectives": [{"metric": "miou", "target": 0.8}]}}`, `{"data_root": "s3://..."}` or
   `{"budget": {"gpu_hours": 20}}`. A changed `data`, `model` or `task` replaces that block whole;
   other blocks keep what you leave out. Never change a number the user did not mention.
2. **Call `replan`** with the `plan_id`, the `change`, the user's `reason` and a new
   `idempotency_key`. The new plan keeps everything else from the old one, links to it
   (`parent_plan_id`) and is queued like a new plan; the old plan is stopped and keeps its history
   (`replaced_by`).
3. **`invalid_task`**: fix what you can from the plan command and retry with a new idempotency key;
   nothing changed. When the plan command lacks what the change needs, start your report with
   `Needs from the user:` and say exactly what is missing; Intake asks and posts a new plan command.
4. **Report** the new `plan_id`, what changed, and that the old plan was stopped.

### How the change is applied

From `CvService.replan` (`khai/harness/cv/loop/service.py`):

- The new plan's task is the old plan's task with the change applied, then completed and checked like
  any new task.
- A change that gives `data`, `model`, `task` or `workflow` replaces that block whole
  (`REPLACED_BLOCKS`). A change that gives `data_root` replaces every dataset. Any other block is
  merged, so `{"budget": {"gpu_hours": 20}}` changes only the GPU hours.
- When the old plan's maximum runtime was a default and the change does not give one, the new plan gets
  the default configured now.
- The old plan is stopped unless it already ended, as in [Stop](#stop). A failed plan that is replaced
  never resumes.
- A plan can be replaced once. A second `replan` of it is refused (`plan_replaced`, with
  `details.replaced_by`).
- The result has the new plan's `plan_id` and `status`, `parent_plan_id` and `parent_status` (the old
  plan's status after the stop).

### Examples

| The user's command (Intake's words) | `change` |
| --- | --- |
| "Raise the target to 0.8 mIoU" | `{"kpi": {"objectives": [{"metric": "miou", "target": 0.8}]}}` |
| "Use the new data at s3://..." | `{"data_root": "s3://..."}` |
| "Allow 20 GPU hours" | `{"budget": {"gpu_hours": 20}}` |
| "Change the target" (no value given) | none: report `Needs from the user:` the new target value |

## What is not a goal change

- **Trying another teacher** is not a goal change: that is your own `propose` decision (the
  `next-teacher` skill), on a `decide` wake-up.
- **A question about the plan** is not a plan command; Intake handles it.
- **Resuming a failed plan** is Intake's `plan_resume`, not a replan.

## Errors

| Code | Meaning | What to do |
| --- | --- | --- |
| `invalid_task` | The changed task cannot be planned (`details.issues`, `details.required_without_default`) | Fix what the command allows, retry with a new key; else `Needs from the user:` |
| `invalid_change` | The `change` is not a JSON object with at least one field | Write the changed fields as an object |
| `plan_replaced` | The plan was already replaced (`details.replaced_by`) | Report the plan that replaced it; do not replan again |
| `loop_finished` | The plan already ended | Report its result; a `stop` has nothing to do |
| `idempotency_key_reused` | The key was used for a different action or arguments | Use a new key |

## Checks before you report

- You called exactly one of `stop` or `replan`, once, for this command.
- The `change` holds only fields the user's command names, with their values as given.
- The report names the plan's status after `stop`, or the new `plan_id`, what changed and the old
  plan's status after `replan`.
- A command you could not carry out starts with `Needs from the user:` and says exactly what is missing.

## Common mistakes

| Mistake | Instead |
| --- | --- |
| Copying the whole task into `change` | Only the changed fields; the rest is kept |
| Filling a value the user did not give ("target 0.8" when they said "higher") | `Needs from the user:` the value |
| Running a segment or a decision in the same wake-up | Handle only the command; the decision comes on its own wake-up |
| Calling `replan` to try another teacher within the same goal | That is your `propose` decision, on a `decide` wake-up |
| Retrying a refused call with the same key and different arguments | A new key for each different call |
| Replanning a plan that was already replaced | Report the new plan (`details.replaced_by`) |
