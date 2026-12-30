---
name: label-check
description: >-
  Remove mined rows whose caption does not fit the image, before a DEFT round trains on them. Load it when the
  plan has a step that uses `label-check`: it says where the step goes in the workflow file, and how to read
  its result.
---

# label-check: is the caption right?

Mining picks rows of the pool that look like the failures of the model. Some of them have a caption that says
something else than the image shows. A model that trains on such a row learns the wrong thing. This step looks at
every mined row, and takes out those that do not fit.

## Where the step goes

In the rounds of a Data Gear, right after `mine`. `collect` then reads its rows, in place of those of `mine`:

```yaml
- id: clean
  uses: label-check
  inputs:
    selection: ${steps.mine.outputs.selection}
    pool: ${steps.pool.outputs.dataset}
- id: collect
  uses: data-gear/train/accumulate
  inputs:
    pool: ${steps.pool.outputs.dataset}
    before: ${vars.rows}
    mined: ${steps.clean.outputs.selection}
    generated: ${steps.generate.outputs.rows}
```

Leave out `generated` when the file has no step `generate`. A round that mines nothing skips this step too.

## The step

| | |
|---|---|
| Input `selection` | The mined rows |
| Input `pool` | The mining pool that they are from |
| Setting `min_score` | A row stays when its caption fits the image at least this well, from 0 to 1. The user approves it with the plan |
| Output `selection` | The rows that are left. It has the same form as the input, so every step that takes mined rows takes it |
| Output `report` | `rows`: how many rows it has looked at. `removed`: how many it took out. `scored_with`: what gave the scores |

## How to read the result

- A small part is removed: that is what the step is for.
- Most rows are removed: `min_score` is too high for these captions, or the pool is not what the user thinks. The
  round then has little to learn from. Say so in the note of `finish`, or ask the user for a lower `min_score`.
- All rows are removed: the round has nothing new to train on, and the loop ends with `no_data_left`.
- A removed row counts as unused. The next round can mine it again, and this step takes it out again.
