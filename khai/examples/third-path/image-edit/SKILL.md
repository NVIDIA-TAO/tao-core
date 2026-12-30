---
name: image-edit
description: >-
  Make new training images for some groups of failures by editing images of the mining pool. It is a third path
  after `route`, beside `mine` and `generate`. Load it when the plan has a step that uses `image-edit`: it says
  where the step goes in the workflow file, and how to read its result.
---

# image-edit: new images for some groups of failures

The user names groups of failures. `route` sends these groups to this step, and to no other one. All other
failures are mined or generated for as before. A round that has none of these groups skips this step.

## Where the step goes

In the rounds of a Data Gear, right before `collect`. `collect` then also reads its rows, as `own`:

```yaml
- id: edit
  uses: image-edit
  inputs:
    routing: ${steps.route.outputs.to_own}
    gaps: ${steps.gap.outputs.gaps}
    pool: ${steps.pool.outputs.dataset}
- id: collect
  uses: data-gear/train/accumulate
  inputs:
    pool: ${steps.pool.outputs.dataset}
    before: ${vars.rows}
    mined: ${steps.mine.outputs.selection}
    generated: ${steps.generate.outputs.rows}
    own: ${steps.edit.outputs.rows}
```

Leave out `generated` when the file has no step `generate`. Only one step of a file can read `to_own`.

## The step

| | |
|---|---|
| Input `routing` | Where each failure goes. It is empty when no failure is for this step |
| Input `gaps` | The gap analysis. It has the names of the groups |
| Input `pool` | The mining pool, whose images are edited |
| Setting `groups` | The groups of failures that it makes images for, such as `accessory=black hat`. The user approves them with the plan. KHAI also gives them to `route` |
| Setting `count` | How many images it makes for each group in a round |
| Output `rows` | The new rows with their images, in the form of those that `generate` makes |
| Output `report` | `images`: how many images it made for each group. `made_with`: what made them |

## How to read the result

- A group has fewer images than `count`: the pool has too few images to start from.
- The step is skipped in every round: the model does not fail on these groups, or a name in `groups` is not
  written as the gap analysis writes it. Tell the user which groups it has found.
- The report of the plan counts the new rows as generated ones.
