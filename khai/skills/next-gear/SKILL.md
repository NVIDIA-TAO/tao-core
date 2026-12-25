---
name: next-gear
description: >-
  Decide which gear of a plan runs next, or that the plan ends here: the Data Gear first, and then another
  gear only when the numbers say that the model still needs it. Load it when the plan waits for you, no step
  has failed, and the status lists `next_gears`.
---

# Which gear runs next

A plan can have more than one gear. Each gear is one workflow, and you decide which one runs next, or that the
plan ends. The numbers decide, not a feeling: the targets, what the last gear has gained, and what is left of
the budget.

KHAI does its part before it wakes you. It offers only what the approved plan allows (`next_gears`). It ends
the plan by itself when the budget or the time is used up, or when no gear is left. So you cannot start a gear
that nobody has approved, and you need not check for it.

## What to read

`status` has all of it:

| Field | What it says |
|---|---|
| `next_gears` | The gears that may run now, and `why` each one is offered |
| `standing` | How the plan would end now (`would_end_as`, `because`). Its `result.targets` has each target with its `value` and whether it is `met` |
| `gears` | What has run: the `reason` why each gear has ended, its `rounds` and `gpu_hours` |
| `budget` | `gpu_hours`, `gpu_hours_used` and `seconds_left`, for all gears together |

## How to decide

1. **Nothing has run yet: run the Data Gear** (`data`). It makes the model better at its task, and every later
   gear works on the best model that it gives.
2. **A gear has ended. Look at the targets first.**
   - Every target is met: nothing has to be better. End the plan with `finish`.
   - A target is missed: look for a gear in `next_gears` that can change the number which falls short.
     No gear in the list can change it: `finish`.

   | Gear | What it changes | It fits best when |
   |---|---|---|
   | `data-2` | How good the model is at its task: another model of the plan starts from the beginning | The target is far away, or the last rounds of the first model brought almost nothing |
   | `hpo` | The same number: the best model is trained again with other training settings, on the same data | The target is close. A search most often brings a small gain |

   The plan may offer both. Take `data-2` first when the target is far away: the search then works on the
   better one of the two models.
3. **Then ask whether it is worth it.** Do not run a gear when:
   - it has run already on the same best model, and there is nothing new for it to work with
   - what is left is clearly too little. Going by `gears`, divide the GPU-hours of the last gear by its rounds.
     When less than one such round is left, no new model comes out of it. A trial of `hpo` costs about as much
     as one round
4. **In doubt, run it.** The user approved the budget for all the gears of the plan, and KHAI keeps to it.

## Then

- **To run a gear:** load the skill `workflow-yaml` and the gear's own skill (`skill` in `next_gears`) in one
  call, and write the workflow file.
- **To end the plan:** `finish`, with a `note` of one or two sentences for the user. Say which number decided:
  "The target was missed by 0.02, and 0.3 GPU-hours are not enough for another round." KHAI scores the test
  set, delivers the best model of all gears and writes the report.

Say in your report which gear you chose and why, with the numbers. It is what you know the next time.
