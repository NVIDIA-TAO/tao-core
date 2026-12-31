---
name: next-gear
description: >-
  Decide which gear of a plan runs first, which one runs next, or that the plan ends here: the Data Gear for
  how good a model is at its task, the Model Gear for speed and memory, and both in this order when the plan
  wants both. Load it when the plan waits for you, no step has failed, and the status lists `next_gears`.
---

# Which gear runs first, and which one next

A plan can have more than one gear. Each gear is one workflow, and you decide which one runs first, which one runs
next, or that the plan ends. What the user wants and the numbers decide, not a feeling: the work of the plan, its
targets, what the last gear has gained, and what is left of the budget.

**The order is your decision alone.** No code of KHAI knows a first gear or an order. `next_gears` lists what can
run, and its order means nothing.

KHAI does its part before it wakes you. It offers only what the approved plan allows and what has something to
work with (`next_gears`). It ends the plan by itself when the budget or the time is used up, or when no gear is
left. So you cannot start a gear that nobody has approved, and you need not check for it.

A plan for a pipeline that this site has added has only one gear, which has the name of the pipeline. Run it.
`change` says whether its file is ready, or whether you write it from step cards (`workflow-yaml` says how).
There is nothing to decide here before it has run, and KHAI ends the plan after it. The rest of this page is
about the gears of KHAI itself.

## What to read

`status` has all of it:

| Field | What it says |
|---|---|
| `work` | What the user has asked for besides the other gears: its `title`, such as a DEFT loop or a training, and its `rounds`. The title `Evaluation (composed)` means that it only scores the model |
| `targets` | What the plan has to reach. `retrieval_map` and other scores say how good the model is at its task. `latency_ms`, `memory_mb` and the like say how fast and how small it is, and only an engine shows them |
| `next_gears` | The gears that may run now, and `why` each one is offered |
| `standing` | How the plan would end now (`would_end_as`, `because`). Its `result.targets` has each target with its `value` and whether it is `met`. A target without a `value` was not measured, and counts as missed |
| `gears` | What has run: the `reason` why each gear has ended, its `rounds` (for `hpo` the trials, for `model` the small copies) and `gpu_hours`. `rounds_taken_over`, if it is there: how many of these rounds an earlier plan had done. They used none of these GPU-hours |
| `budget` | `gpu_hours`, `gpu_hours_used` and `seconds_left`, for all gears together |

## How to decide

1. **Nothing has run yet: choose the first gear by what the plan wants.** Read `work` and `targets`:

   | The plan wants | Run first | Then |
   |---|---|---|
   | A model that is better at its task, or to know how good it is: a target for a score such as mAP, or a `work` that does more than score the model (a DEFT loop, a training, a gap analysis, mining) | `data` | See 2 |
   | Only speed, less memory or small copies: `work` only scores the model, and no target for a score has a number | `model` | The plan needs no `data`: the Model Gear scores the start model itself |
   | Both | `data` | `model`, when `data` has ended |

   Never run `model` first in a plan that also trains. Its copies would be made of the start model, and the better
   model needs new ones, so their GPU-hours are lost. When `next_gears` has only one gear, run that one.

   This also holds for a plan that goes on from an ended one (`earlier_plan`): KHAI does not repeat what was
   finished there, so the gear soon comes to what is new.
2. **A gear has ended. Look at the targets first.**
   - Every target is met: nothing has to be better. End the plan with `finish`. (One exception: the plan
     has no limit on speed or memory, but `next_gears` has `model`. Then the user has asked for the small
     copy itself: run it.)
   - A target is missed: look for a gear in `next_gears` that can change the number which falls short.
     No gear in the list can change it: `finish`.

   | Gear | What it changes | It fits best when |
   |---|---|---|
   | `data-2` | How good the model is at its task: another model of the plan starts from the beginning | The target is far away, or the last rounds of the first model brought almost nothing |
   | `hpo` | The same number: the best model is trained again with other training settings, on the same data | The target is close. A search most often brings a small gain |
   | `model` | How fast the model is and how much memory it takes, on the GPU that it will run on. It makes small copies of the best model, each with its engine. A copy is never more accurate than its model | Every target for accuracy is met, and a limit on speed or memory is missed or was not measured |

   The plan may offer several. Take `data-2` before `hpo` when the target is far away: the search then works
   on the better one of the two models. Take `model` last: while a target for accuracy is missed, no copy can
   meet every target, and its GPU-hours are lost.

   `next_gears` can have other gears too, which somebody has added to KHAI. Load the skill of such a gear
   (`skill`) before you decide: it says what the gear changes, what has to run before it, and when it is worth its
   GPU-hours. The user has approved it by its name, so run it unless its skill or the numbers speak against it.
3. **The small copies all miss something** (`model` has ended with `no_fit`). `because` says what each one
   misses. Look at the last copy:
   - It is accurate enough, but too slow or too large: another training changes nothing there, because the
     model keeps its size. `finish`, and name that limit in the note.
   - It is not accurate enough: a better model has more to lose. Run `data`, `hpo` or `data-2`, if there is one. That
     gear does not stop at the target, which the model had met before. It looks for the best model that it can
     find, so its `target` in `plan_values` has no number. After it, `model-2` makes copies of the new model.
4. **Then ask whether it is worth it.** Do not run a gear when:
   - it has run already on the same best model, and there is nothing new for it to work with
   - what is left is clearly too little. Going by `gears`, divide the GPU-hours of the last gear by its rounds,
     without those that were taken over. When less than one such round is left, no new model comes out of it. A
     trial of `hpo` costs about as much as one round. A small copy costs less, because nothing is trained for it
5. **In doubt, run it.** The user approved the budget for all the gears of the plan, and KHAI keeps to it.

## Then

- **To run a gear:** load the skill `workflow-yaml` and the gear's own skill (`skill` in `next_gears`) in one
  call, and write the workflow file.
- **To end the plan:** `finish`, with a `note` of one or two sentences for the user. Say which number decided:
  "The target was missed by 0.02, and 0.3 GPU-hours are not enough for another round." KHAI scores the test
  set, delivers the best model of all gears and writes the report.

Say in your report which gear you chose and why, with the numbers. It is what you know the next time.
