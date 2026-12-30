---
name: propose
description: >-
  Choose the training settings of one trial of a search (HPO): random or grid, by a fixed rule and without a
  language model. Load it with the skill hpo-gear to write the workflow file of a gear hpo, or to explain why a
  trial had its settings and why a search ended with no_settings_left.
---

# hpo-gear/propose: the settings of one trial

**Runs as:** a fixed rule inside KHAI (`scripts/propose.py`), not a Job. It needs no GPU and no language
model, and takes well under a second. **Comes first** in each round of the loop. **Feeds:** the training step.

## In KHAI

Step card (`skill.yaml`): `hpo-gear/propose`. It takes no input and has no setting: KHAI gives it the search that
the user has approved, the number of the trial, and the settings that all trials share.

| Output | What it is |
|---|---|
| `hyperparameters` | The settings of this trial, by dotted name, such as `{"train.optim.vision_lr": 0.00002}`. Connect it to the setting `hyperparameters` of the training step. It is empty for the trial with the settings of the plan |
| `is_default` | `true` for that trial |
| `found` | `false` when the search has nothing else to try. The loop then ends with `no_settings_left`, and this round is no trial |

## The rule

1. **Trial 1 has the settings of the plan, unchanged.** It is the point that the other trials are compared
   with. When the Data Gear has had the same training already (the same rows, epochs and number of GPUs), KHAI
   takes the saved model and trains nothing. (`default_first: false` in the request turns this trial off.)
2. **`random`** draws a value for each setting of the search from its range. A learning rate is drawn by its
   order of magnitude. The values follow from the `seed` and the number of the trial, and from nothing else: the
   same plan always has the same trials.
3. **`grid`** goes through all combinations in a fixed order, with `grid_points` values for each range (a range
   with a `step` has every step). A plan with fewer trials than combinations tries only the first ones.
4. Settings that an earlier trial has had already, or that the model does not take, are passed over. After
   `sample_attempts` of them in a row the search is over (`found: false`).

No trial looks at the score of another one. So trials can run side by side, and a trial that fails costs the
others nothing.

## What is searched

`plan_values.hpo.search.space` in the status lists it: each setting with its range (`low`, `high`, `scale`,
`step`) or its `choices`. It is the model's own search space with the changes that the user wanted. A setting
that the user has fixed is not in it. You cannot change it in the file: a user who wants to search something else
asks for a changed plan.
