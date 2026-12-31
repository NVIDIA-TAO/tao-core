# Add a gear of your own

A plan is made of gears that run one after the other. The plan supervisor decides which one runs first and which one next. KHAI
has three: the Data Gear (DEFT, `data`), the search for better training settings (`hpo`) and the Model Gear (a model that is fast
enough on a device, `model`). You can add another one next to them. A gear is a folder in `khai/skills/`. No file outside this
folder has to change.

Status: implemented. In the tests the example runs in whole plans with a made-up model. It has also run once with a real model
(`siglip2-pas`), after one short round of DEFT: `retrieval_map` on the proxy set went from 0.630 to 0.677.

## When to take a gear

| You want | What fits |
| --- | --- |
| One more step in the DEFT loop | [A step of your own](add-your-own.md) |
| Something that is done with the best model of the plan, or with its start model | A gear |
| Other work that needs no DEFT loop before it | [A pipeline](add-a-pipeline.md) |

## The smallest gear: a skill without Python code

[`khai/examples/own-gear/polish/`](../../khai/examples/own-gear/polish/) trains the best model a few epochs more, and keeps
the better one. It has two files:

```text
khai/skills/polish/
  SKILL.md         # what the gear does, and what the user is asked
  workflow.yaml    # its steps
```

The front matter of `SKILL.md` makes it a gear:

```yaml
name: polish
description: >-
  Train the best model of the plan a few epochs more, …
gear: polish            # its name in a plan
asks:                   # what the user is asked. Leave out what a step card says already
  extra_epochs: {type: integer, min: 1, max: 50, default: 2, description: How many epochs to train the best model more}
```

`workflow.yaml` takes the best model from the gear before, and the answer from the plan:

```yaml
- id: train
  uses: data-gear/train/train
  inputs:
    checkpoint: ${gears.data.best.checkpoint}
    rows: ${gears.data.rows}
  with: {epochs: "${plan.extra_epochs}"}
```

**Steps of its own** can go into the folder of the gear, as in KHAI's own gears: `khai/skills/polish/sharpen/` with a
`SKILL.md` and a `skill.yaml`, both with `name: sharpen`. The workflow file then says `uses: polish/sharpen`. How to write
one: [a step of your own](add-your-own.md).

Check it first: `khai workflow check <folder>` says what the gear runs, what the user can give, and what is wrong. Then copy the
folder to `khai/skills/polish` and start the gateway again. Then the user can ask for it, and the request says:

```yaml
gears:
  polish: {extra_epochs: 4}
```

## What KHAI does with it

1. **The agents know it.** Intake and the CV agent see it in the catalog (`planning.gears`), with its description and its
   questions.
2. **KHAI checks the answers in code**: the type, the smallest and the largest value, and whether a file is there. A question
   without a rule in `asks` has the rule of the step card that reads the answer.
3. **The user sees the gear in the proposal**, with every value. A file that the user names is pinned by its SHA-256.
4. **KHAI offers it as soon as there is what its workflow file reads.** A file that reads `${gears.data.…}`, as this one does,
   needs a gear before it. A file that reads only `${plan.…}`, such as `${plan.start_checkpoint}`, can run as the first gear of
   a plan. The plan supervisor decides when it runs and whether it is worth its GPU-hours. It reads your `SKILL.md` for that,
   so write there when the gear helps, when it does not, and what has to run before it.
5. **The plan supervisor writes the workflow file** from yours. It may only use the step cards that your file uses. Steps that
   need the test set are left out when the plan has none.
6. **The report has a part "Gear polish"**, with the scores before and after.

## With Python code: `gear.py`

You need code only when the general rules do not fit. Name the file in the front matter:

```yaml
gear: polish
code: gear.py
```

`gear.py` has a class `Gear` that extends the one of KHAI. Write only the methods that are different:

```python
from khai.harness.cv.plan import gear as general


class Gear(general.Gear):
    order = 30                      # its place among the gears on offer

    def offers(self, now):
        """Only when the target is missed."""
        if now.better is not None:  # why a better model could help
            yield from super().offers(now)
```

| You want to change | Method or value |
| --- | --- |
| What the user is asked, with more than simple questions | `questions` (a `Document` class), `complete`, `shown` |
| What the proposal says about it | `limits_text`, `warnings` |
| When it has something to work with, and on which model | `offers` |
| Whose result it goes on from | `source` |
| Which ready file it starts from, and what to change in it | `file` |
| What its workflow file may use | `approved` |
| What the user hears after a round and at the end | `round_text`, `ended_text` |
| Its part of the report | `section`, `next_step` |

The gears of KHAI are made in the same way: [`data-gear/gear.py`](../../khai/skills/data-gear/gear.py) and
[`hpo-gear/gear.py`](../../khai/skills/hpo-gear/gear.py). `model-gear` has no such file: it is only a skill. The base class with all methods is `harness/cv/plan/gear.py`.

## What a gear cannot change

These rules are in KHAI's own code, and `gear.py` has no method for them:

- A gear runs only when the user has approved it.
- The plan keeps to its budget and its time, and never tries more models than approved.
- Nothing trains on the test set or chooses a model with it.
- KHAI judges the targets by the measured scores.

**The code is trusted.** KHAI loads it into the process of the gateway, so it can do everything that the gateway can. KHAI
cannot stop it when it hangs. Keep it short: long work belongs in a step that runs in a container. Scripts that an agent writes
are never loaded in this way. They run in a sandbox.

**Start the gateway again after a change** of `gear.py`, `SKILL.md` or `workflow.yaml`. A gateway that runs in OpenShell or
Docker has the skills in its image, so build the image again first (`khai/scripts/build_image.sh`).
