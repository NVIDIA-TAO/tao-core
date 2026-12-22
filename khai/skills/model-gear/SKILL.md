---
name: model-gear
description: >-
  Optimize a supplied model on named deployment targets, or write and repair the
  Model Gear workflow of an approved plan. A plan evaluates lower precision copies
  of its best model, builds TensorRT engines and measures them on the target GPU.
  Use to explain which variants met the target or missed a limit.
images:
  pytorch: ghcr.io/nvidia-tao/khai-pytorch@sha256:1f1d345596033b3057e161adb74ae7d1e3eae5895d88f5494a1c1c5d92be5553
  deploy: ghcr.io/nvidia-tao/khai-deploy@sha256:a5afc822b8662b64a299d3a12ae50bdf5fd6573c49727d273c9afa74dceb07a8
  data_services: ghcr.io/nvidia-tao/khai-data-services@sha256:f2ab2e1d70e833bb9493705f9a74383b654496917a9886a8f5b586d42a60ac94
gear: model
code: gear.py
---

# Model Gear

## Optimize a supplied model in Intake

For standalone work, obtain the model and weights, representative inputs, evaluation
protocol, objective, constraints, requested devices and budget. Deliver a verified choice
and its evidence for each target. Keep training in its approved CV plan. Script evidence
cannot certify a plan KPI.

### Choose how to run

Load `run-code` by name. Use its `environments/SKILL.md` to discover available targets and
profiles with `execution_environments`. Never substitute another device. Check artifact IDs
with its `artifacts/SKILL.md` and read `approval/SKILL.md` for operator review rules.

- **Direct jobs.** For exploratory work or a custom sequence, Intake follows the guides
  below. Request review with `exec_python` or `exec_bash` by including `target` and
  omitting `approval_id`. After approval run the stored job with `exec_bash` and only
  `approval_id`, or follow `run-code` for an explicit or monitored launch.
- **Predefined workflow.** When `run_skill_workflow` is offered on registered OpenShell
  targets and a compatible reviewed Python driver is available, read `execution.yml`.
  It runs inspect, baseline, compile, verify, benchmark and select-best on one target.
  Supply `workflow="model-gear"`, a fresh `request_id`, `target`,
  `environment` and `inputs` containing the `driver`, `model` and `examples` artifact IDs.
  Confirm the driver's evaluation method and thresholds match the request. The sample
  ONNX driver checks one batch on CPU. It cannot measure GPU latency or task accuracy.
  Check status with the same `request_id` alone. Follow `run-code` approval guidance
  to advance the workflow. Inspect the report and published IDs before accepting a result.

Only run model code on the isolated worker. Check completion, cleanup and published outputs
after each job. On uncertain submission or cleanup, stop work on the affected route, read
`recovery/SKILL.md` from `run-code` and give the operator the job ID. Never replay it.

### Decide the next step

Use `skill_load` with `name="model-gear"` and the exact `file` below. Reuse guides already
in context. For a predefined workflow use the same checks when reviewing each step.

1. Read `inspect/SKILL.md` before inspecting inputs, model semantics and runtime support.
   Use `references/evidence.md` to track comparable results and budget across devices.
2. Read `baseline/SKILL.md` before establishing the control on each requested device.
3. Read `profile/SKILL.md` before choosing a change or reviewing the compilation strategy.
   Follow only the applicable guides, in the order required by the backend.
   - Before graph export or rewriting, read `references/export.md`.
   - Before reducing precision or calibrating, read `references/quantize.md`.
   - Before replacing a kernel or adding a plugin, read `optimize-kernel/SKILL.md`.
   - Before building an engine or native library, read `build-candidate/SKILL.md`.
4. Read `verify/SKILL.md` before testing correctness. Reject failing candidates.
5. Read `benchmark/SKILL.md` before timing passing candidates against that device's control.
6. Read `select-best/SKILL.md` before retaining a result, trying another change or stopping.
   Track total device time and candidates. Reserve budget for final validation. Stop on
   success, exhaustion of eligible changes or insufficient budget for the next job.

## Build a smaller model in an approved plan

The other gears make a model more accurate. The Model Gear takes the best model and makes a copy of it at a
lower precision. The copy is smaller and faster, and it loses some accuracy. One copy is one round of the loop:

```
ROUND n  pick (FP16, then INT8) ─ quantize ─┬─ evaluate on proxy ─────────┬─ judge (take it, go on, or stop)
                                            └─ export ─ compile ─ measure ─┘
```

**What it starts from:** the best model so far, `${gears.data.best.checkpoint}`.
**What it gives:** `best`, the first copy that meets everything, with its score, its ONNX graphs, its engines and
what was measured. When no copy does, `best` is empty and the plan keeps the model that it had. `tried` lists
every copy with its numbers and with what it misses.

Nothing is trained, so a round costs less than one of the Data Gear: one evaluation, and the time to build and
measure the engines.

## Write the file

**1. Copy `workflow.yaml`.** Without a test set, take out `benchmark`, `final:` and every line that reads
`steps.benchmark.`. The status lists under `leave_out` what this plan does not need.

**2. Read the right gear.** The file says `${gears.data.best.checkpoint}`. When the best model comes from another
gear, such as `hpo`, the status says so under `change`: write that name instead, in both places.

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
