---
name: model-gear
description: >-
  The Model Gear of a plan: small copies of the best model, FP16 first and then INT8. Each copy is scored, built
  as a TensorRT engine and measured on the GPU that the model will run on: its latency, its memory and its size.
  The first copy that meets the target and every limit is the result. It can be the only gear of a plan, for a user
  who has a good model already. Holds the ready workflow file of the gear. Load it to write or repair the
  workflow file of a gear model, or to explain which copies were tried and what each one missed.
images:
  pytorch: ghcr.io/nvidia-tao/khai-pytorch@sha256:1f1d345596033b3057e161adb74ae7d1e3eae5895d88f5494a1c1c5d92be5553
  deploy: ghcr.io/nvidia-tao/khai-deploy@sha256:a5afc822b8662b64a299d3a12ae50bdf5fd6573c49727d273c9afa74dceb07a8
  data_services: ghcr.io/nvidia-tao/khai-data-services@sha256:d74b81514e8f13c1f31c94055f31ef28e73e36301533eb22f4103674c35a428f
gear: model
code: gear.py
---

# The Model Gear: a copy that is small and fast enough

The other gears make a model more accurate. The Model Gear measures and changes how fast a model is and how much
memory it takes. It takes the best model and makes a copy of it at a lower precision. The copy is smaller and
faster, and it loses some accuracy. One copy is one round of the loop:

```
ROUND n  pick (FP16, then INT8) ─ quantize ─┬─ evaluate on proxy ─────────┬─ judge (take it, go on, or stop)
                                            └─ export ─ compile ─ measure ─┘
```

**What it starts from:** the best model so far.

- A gear has run before it: the best model of that gear, `${gears.data.best.checkpoint}`.
- It is the first gear of the plan: the start model, `${plan.start_checkpoint}`. It scores that model first (the step
  `original`), so that everybody can see what a copy has lost.

**What it gives:** `best`, the first copy that meets everything, with its score, its ONNX graphs, its engines and
what was measured. When no copy does, `best` is empty and the plan keeps the model that it had. `tried` lists
every copy with its numbers and with what it misses.

Nothing is trained, so a round costs less than one of the Data Gear: one evaluation, and the time to build and
measure the engines.

## Match the request to the plan

Use the steps in `workflow.yaml`. Compare against the input checkpoint's score on the same frozen proxy.

- `model-gear/ladder/pick` chooses the precision and `model-gear/quantize` creates the candidate.
- `data-gear/evaluate` scores that PyTorch checkpoint. Keep the final test set out of selection.
- `model-gear/export` writes the graphs. `model-gear/compile` builds the engines and `model-gear/measure`
  benchmarks them on the planned deployment GPU at the approved batch size.
- `model-gear/ladder/judge` checks the score and measurements together. Use `tried` to explain each decision.

For an exploratory script, follow `run-code` if available. Keep its results separate from the plan's scores.

## Write the file

**1. Copy `workflow.yaml`.** Without a test set, take out `benchmark`, `final:` and every line that reads
`steps.benchmark.`. The status lists under `leave_out` what this plan does not need.

**2. Copy the right model.** The file is written for a Model Gear that comes after a Data Gear, and has the step
`original` for one that comes first. The status says under `leave_out` and `change` what fits this plan:

| This gear | `${gears.data.best.checkpoint}` | The step `original` |
|---|---|---|
| is the first one of the plan | Write `${plan.start_checkpoint}` instead, everywhere | Keep it |
| comes after `data` | Keep it | Take it out, and the line `baseline` under `deliver:` |
| comes after another gear, such as `hpo` | Write the name of that gear, everywhere | Take it out, and the line `baseline` under `deliver:` |

**3. Leave the settings out.** The precisions, the GPU and the batch of the deployment and every limit are in the
approved plan (`plan_values.model`), and KHAI refuses a file that changes them.

**4. Keep the wiring.** The calibration data goes to `pick`, and `quantize` reads it from there, because only an
INT8 copy takes any. `judge` reads the results of this round alone.

**5. Where it runs.** `compile` and `measure` need the type of GPU that the model will run on: an engine built on
another one does not run there. The other steps run where the plan runs. When no worker with that GPU is
connected, these two steps wait for one.

## How the gear ends

| Reason | Meaning |
|---|---|
| `target_met` | A copy meets the target and every limit of the plan. It is `best` |
| `no_fit` | No copy does. Either no precision is left, or a copy was not accurate enough: one at a lower precision would lose even more. `tried` says what each copy misses |
| `max_rounds` | Every precision of the plan has run. (The last one ends with a reason above) |
| `budget`, `wall_clock` | The GPU-hours or the time of the plan are used up |

## When a step has failed

See the skill `workflow-yaml`, "When a step has failed". Two errors have a cure of their own:

- **`export` of an INT8 copy: "needs ModelOpt's CUDA extension".** Write the graphs on the CPU: add
  `runtime: {export.on_cpu: true}` under `with:` of `export`. It takes longer and changes nothing in the result.
- **`quantize`: "already quantized".** The file makes a copy of a copy. Read the best model of an earlier gear.

A copy that misses a limit is no failure. Do not repair it.

## What to say in the report

- For each copy: its precision, its score beside the score of the model that it was made from, and what was
  measured on which GPU.
- When no copy fits, which number was missed and by how much. The user can then relax the limit, allow another
  model, or ask for more data.
- The score is the one of the PyTorch copy. KHAI cannot score an engine yet, and its answers can differ a little
  from those of the copy. Say this when the score is close to the target.
