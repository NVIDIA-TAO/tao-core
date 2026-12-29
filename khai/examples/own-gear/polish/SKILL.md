---
name: polish
description: >-
  Train the best model of the plan a few epochs more, on the rows that the DEFT loop has collected, and keep the
  result only when it is better. For a user who asks for a last, longer training of the best model. Holds the ready
  workflow file of the gear.
gear: polish
asks:
  extra_epochs: {type: integer, min: 1, max: 50, default: 2, description: How many epochs to train the best model more}
---

# polish: train the best model a little more

This is an example of a gear of your own next to DEFT. It has no Python code: this file and `workflow.yaml` are all
of it.

The DEFT loop trains from the start model in every round. This gear goes on from the best model instead:

```
train the best model for extra_epochs ─ evaluate on proxy ─ keep the better one
```

**What it starts from:** the best model with its score (`${gears.data.best}`), and the rows of the DEFT loop
(`${gears.data.rows}`).
**What it gives:** `best`. When the result is not better, that is still the model from before.

## When it is worth its GPU-hours

It costs about as much as one round without mining. It helps when the last rounds still brought a better score. It
does not help when the loop has ended because more rounds brought nothing (`no_gain`).

## Write the file

Copy `workflow.yaml`, write the lines under `metadata`, and make the changes that the plan's status lists under
`change` and `leave_out`. The number of epochs is in the approved plan, so leave the line as it is.

## What to say in the report

The score before and after, and whether the model was kept.
