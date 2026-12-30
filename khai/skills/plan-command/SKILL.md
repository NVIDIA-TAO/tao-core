---
name: plan-command
description: >-
  Handle the user's plan command when you are woken for a `command`: change the plan with `replan`, or
  stop it when you have the tool `stop`, then report what you did.
---

# Handle the user's plan command

Your task has the plan command: its `kind` is `change` or `stop`, and its `text` is what the user
wants, in Intake's words. Handle only this one, even when the status lists more `commands`: you are
woken for each.

## Change

The user wants the plan to do something else: another KPI target or metric, other data, more or fewer
rounds, another method or training setting, more budget. A plan is never edited: `replan` makes a new
one from it, with the change. (With the tool `propose`, trying the next teacher of the plan is not a
change: that is your own decision.)

1. **Look at what the plan is now**: `spec.source_task` in `plan` is its request.
2. **Write only the fields that change** as the `change`, nested as in that request:

   | The user wants | `change` |
   |---|---|
   | another target | `{"kpi": {"objectives": [{"metric": "retrieval_map", "target": 0.8}]}}` |
   | 4 rounds | `{"deft_mining": {"iterations": 4}}`, under the name of the plan's `workflow` |
   | 20 GPU-hours | `{"budget": {"gpu_hours": 20}}` |
   | at most 4,000 mined rows in a round | `{"methods": {"mining": {"name": "knn_embedding", "params": {"max_samples": 4000}}}}`, with the mining method that the plan has (`plan_values` in the status) as the `name`. `null` in place of the number means that there is no limit. In both cases no agent limits the rows any more |
   | another training setting | the whole `model` block of the request, with the setting under its `config` |
   | a search for better training settings | `{"gears": {"hpo": {}}}`, with `trials` or a `space` in it when the user said so; `{"gears": {"hpo": null}}` takes the search out |
   | a limit on the speed | `{"kpi": {"guards": [{"task": "system", "metric": "latency_ms", "max": 5}]}}`. KHAI then adds small copies of the model by itself, when it can build an engine for the user's GPU |
   | small copies of the model | `{"gears": {"model": {}}}`, with `precisions` in it when the user said so; `{"gears": {"model": null}}` takes them out |
   | one more step, which this site has added | `{"extra_steps": [{"uses": "label-check", "purpose": "<what the user wants it for>"}]}`, with `settings` in it when the user said so. `planning.extra_steps` in `catalog` lists these steps. The new list takes the place of the old one, so also write the steps that stay; an empty list takes all of them out |
   | another answer to a question of a pipeline that this site has added | `{"values": {"epochs": 5}}`, in the groups of the request: `{"values": {"data": {"images": "/data/new"}}}`. The answers that you leave out stay |
   | a step of such a pipeline on another machine | `{"place": {"pose-predict": {"gpu_type": "Jetson Thor"}}}`, by step card, or with a `worker` (its id). With `null` for the step card, it runs on any worker of the plan again |

   A `data`, `model`, `task` or `workflow` in the change replaces that block whole, so write all of it. So
   does a list, such as `guards`. Every other block keeps what you leave out. Never change a number that the
   user did not mention.
3. **Call `replan`** with the `plan_id`, the `change`, the `reason` (what the user wants, in one
   sentence) and a new `idempotency_key`. It answers with one of these:

   | The answer has | It means |
   |---|---|
   | a new `plan_id` | The changed plan has taken the place of the old one, which is stopped and keeps its history. It does not repeat a finished step that the change has nothing to do with |
   | `approval_needed` | The changed plan is a proposal now, because it can cost more or does something new. KHAI shows it to the user. The old plan goes on until they approve it. Do not call `replan` again |

4. **When it is refused**, nothing has changed:

   | Code | What to do |
   |---|---|
   | `invalid_task` | `details.issues` says what is wrong. Fix how you wrote the change and call it again with a new `idempotency_key`. When only the user can say what is missing, start your report with `Needs from the user:` and say exactly what: Intake asks them |
   | `invalid_change` | The message says what is wrong with the change. A plan never becomes one for another pipeline, for example: then report that the user needs a new plan for it |
   | `nothing_left` | The old plan has used already what the change would leave. Report that, with the numbers of the message |
   | `no_command`, `plan_replaced` | The command was handled already. Report how the plan stands |

5. **Report** what has changed, with the numbers before and after, and the new `plan_id`; or that the
   change waits for the user's approval, and why it needs one. The user reads this.

## Stop

When you have the tool `stop`: call it with the `plan_id`, the user's `reason` and a new
`idempotency_key`. A plan that runs nothing stops at once. Another one is `stopping` until what runs has
ended. Report the status after that.

Without that tool, KHAI has stopped the plan itself. Report how it stands.
