---
name: hpo-gear
description: >-
  The HPO gear of a plan: a search for better training settings (learning rates, weight decay, warm-up,
  schedule). Each trial trains the start model once more on the data of the Data Gear, with other settings, and
  the best model is kept. Holds the ready workflow files of the gear. Load it to write or repair the workflow
  file of a gear hpo, or to explain what a search has done and why it ended.
images:
  pytorch: ghcr.io/nvidia-tao/khai-pytorch@sha256:1f1d345596033b3057e161adb74ae7d1e3eae5895d88f5494a1c1c5d92be5553
  data_services: ghcr.io/nvidia-tao/khai-data-services@sha256:f2ab2e1d70e833bb9493705f9a74383b654496917a9886a8f5b586d42a60ac94
gear: hpo
code: gear.py
---

# HPO: a search for better training settings

The Data Gear changes the data that a model is trained on. HPO keeps the data and changes how the model is
trained. One training is one trial, and one trial is one round of the loop:

```
TRIAL n  propose (settings by a fixed rule) ─ train from the start model ─ evaluate on proxy ─ keep the better model
```

**What it starts from:** the best model so far with its score, and the data that this model was trained on. Both
come from the gear before: `${gears.data.best}` and, after a DEFT loop, `${gears.data.rows}`.
**What it gives:** `best`. When no trial is better, that is still the model of the gear before.

One trial costs about as much as the training and the evaluation of the last round of the Data Gear.

## Write the file

**1. Take the ready file that fits the plan.** `start_from` in the status names it:

| The Data Gear of the plan | File |
|---|---|
| is a DEFT loop (it mines or generates rows) | `workflow.yaml` |
| trains once, on a training set of the user | `workflows/training-set.yaml` |

Without a test set, take out `benchmark`, `final:` and every line that reads `steps.benchmark.`.

**2. Read the right gear.** The files say `${gears.data.…}`. When the best model comes from another gear, such as
`data-2`, the status says so under `change`: write that name instead, in every place.

**3. Leave the settings out.** How many trials, which settings are searched, between which values, how many
epochs: all of it is in the approved plan (`plan_values.hpo`), and KHAI refuses a file that changes it. Never
write settings for a trial yourself. Keep the line `hyperparameters: ${steps.propose.outputs.hyperparameters}`:
without it every trial would be the same training.

**4. These two numbers are yours**, because they cannot change a result:

| Line | What to write |
|---|---|
| `at_once` | How many trials may run side by side. Good is the number of GPUs that the plan may use, divided by those of one trial. More does no harm: a trial waits until its GPUs are free |
| `allow_failed` | How many trials may fail before the gear stops and KHAI wakes you. A quarter of the trials is a good number |

## How the search ends

The run gives one of these reasons. The best model so far is always handed on.

| Reason | Meaning |
|---|---|
| `target_met` | A trial has reached the target. The trials that still ran are stopped |
| `max_rounds` | Every trial of the plan has run |
| `no_settings_left` | The search has no other settings to try. That can happen when only a few choices are searched |
| `budget`, `wall_clock` | The GPU-hours or the time of the plan are used up |

A trial without a better model is no reason to stop: the next one has other settings.

A search can also run because no small copy of the model meets every target, although the model itself does (skill
`next-gear`). Then it never ends with `target_met`: it runs every trial, and gives the best model that it finds.

## When trials fail

A failed trial only loses its own round. When more trials fail than `allow_failed` says, the gear stops and you
decide (skill `workflow-yaml`, "When a step has failed"). Look at the settings of the failed trials first
(`step_result` of `trials.propose`):

- **They have the same cause**, such as too little GPU memory for a large LoRA rank: the trials that are left
  would fail in the same way. End the gear with `workflow_cancel`. The best model so far stays, and in your
  report you say which settings the model cannot be trained with.
- **They have nothing in common** (a server or a worker had a bad moment): run the step again.

## What to say in the report

How many trials have run, the score of the best one beside the score of the gear before, and which settings it
had. When no trial was better, say that: the settings of the plan were already good ones.
