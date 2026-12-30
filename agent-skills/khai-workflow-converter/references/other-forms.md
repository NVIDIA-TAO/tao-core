# A step in DEFT, a gear, a rule in Python, a model

Most conversions are pipelines, and need nothing of this page. Read it when the work has to fit into a plan of KHAI's own.

**DEFT** is KHAI's loop that improves a model in rounds: score it, find the failures, mine or generate training data for them, train again, keep the better model. It is the master skill
`data-gear`. A plan is made of **gears** that run one after the other: `data` (DEFT), then perhaps `hpo` (a search for better settings) and `model` (small copies with TensorRT).

For all of these, look into the `tao-core` checkout: the files there are the truth for the installed version. The formats that start with `khai.` are KHAI's own JSON forms, and KHAI checks them.

## A step inside DEFT

For example: check the mined rows before the training.

| | |
|---|---|
| Example | `khai/examples/skills/label-check/` |
| Page | `docs/harness/add-your-own.md` |
| Folder | `khai/skills/<name>/`. No master skill of your own |
| Image | Its address goes into the front matter of `khai/skills/data-gear/SKILL.md`, under `images:` |
| Inputs and outputs | KHAI's formats, so that the steps beside it can read them: `khai.selection` (mined rows), `khai.dataset.v1` (a data set), `khai.gap-analysis` (failures) and others. `docs/harness/cv-workflow-steps.md` has the table |
| SKILL.md | Must have the block of YAML that puts the step into the loop, and the line of the next step that reads its result now |

The old program surely has its own form of rows. Convert it at the edge: a wrapper in `scripts/` reads KHAI's form, calls the proven program, and writes KHAI's form again. Copy the way in which
`label-check/scripts/check.py` finds the images: KHAI gives each file by its SHA-256.

A **new way to make training data** is a "third path" next to mining and generation: `khai/examples/third-path/image-edit/`.

## A gear after DEFT

For example: train the best model a few epochs more, or test it on a device.

| | |
|---|---|
| Example | `khai/examples/own-gear/polish/` |
| Page | `docs/harness/add-a-gear.md` |
| Folder | A master skill like a pipeline, with `gear: <name>` in its front matter |
| It may use | Its own steps, and KHAI's steps such as `data-gear/evaluate` |
| It gets | `${gears.data.best}` (the best model with its score), `${gears.data.best.checkpoint}`, `${gears.data.rows}` |
| It gives | `deliver: {best: …}` when it makes a better model |

`final:` steps score the test set, once, after the last gear. Nothing else in a gear may read it. `gear.py` is needed only when the general rules do not fit.

A plan with your gear always starts with DEFT. When the work does not need that, take a pipeline.

## A rule in Python

A gear and DEFT can have steps of `type: code`: a Python function that KHAI calls inside its own process. A pipeline cannot: there, write a small `docker` step.

```yaml
task:
  type: code
  function: scripts/keep_best.py:keep_best      # the file in this skill, and the function
```

```python
def keep_best(call):
    """call.inputs and call.settings have the values of the step."""
    ...
    return {"best": best, "report": report}     # the outputs of the card
```

- Only Python's standard library and `khai.core`. No GPU, no network, no large files.
- It must end in a moment. KHAI cannot stop it when it hangs, and it has all rights of the gateway. So never put code there that somebody has not read, or that an agent has written during a run.
- Its outputs have no `path`.
- Copy one of KHAI's: `khai/skills/data-gear/keep-best/`.

## A model of their own in DEFT

When DEFT itself fits, and only the model is new (another detector, another re-identification model), no skill has to be converted. The model has to be written into the training image (`tao-pytorch`), which then tells KHAI
about it, and needs one line under `models:` in the master skill. That is a programming task with its own page: `docs/harness/add-a-model.md`.

It is not worth it when the model cannot be scored on failures and mined for. Then a pipeline with the proven training is the better way.

## How to decide

1. Must the result be a better model by KHAI's DEFT loop? No: **pipeline**.
2. Yes, and their work happens inside each round: **step in DEFT**.
3. Yes, and it happens once after the loop: **gear**.
4. Yes, and only the model is different: **model**.

When you are not sure, build the pipeline first. Its steps can be used in a gear later, because a step card is the same in both.
