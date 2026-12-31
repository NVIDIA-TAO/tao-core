---
name: model-gear
description: >-
  The Model Gear: optimize a given model for an edge device (NVIDIA Jetson) until it meets a target latency or FPS
  and keeps its accuracy, from the user's model name, PyTorch checkpoint, dataset, device and budget. There is no
  fixed workflow: it says which ops exist (export, quantize, edit-graph, build-plugin, compile, run-engine, measure,
  evaluate, profile-engine, profile-kernels), the image and machine of each, how to build a baseline, what may be
  changed and what is fixed, and the loop for making a model faster. Its other skills teach TensorRT plugins, CUDA
  kernels, platforms, nsys and ncu. Load it first for any work on the speed of a model on a device.
images:
  pytorch_int8: ghcr.io/nvidia-tao/khai-pytorch@sha256:68e909ba628be1d0ec50114d04e078b672bd604fac39ea54c9d1664924970e96
  deploy_jetson: ghcr.io/nvidia-tao/khai-deploy@sha256:4b5db637e3f6aa8bb16f6ed45a909b8bcc9f082e1b6e742841dc2307a86596f2
gear: model
asks:
  deployment:
    device: {type: string, description: "The device that the model will run on, such as Jetson AGX Thor"}
    gpu_type: {type: string, description: "The type of its GPU, as the worker on it registers it"}
    runtime: {type: string, default: tensorrt}
    batch: {type: integer, min: 1, default: 1}
  limits: {type: array, default: [], description: "The budget, such as {task: system, metric: latency_ms, max: 33.3}"}
steps:
  - model-gear/export
  - model-gear/quantize
  - model-gear/edit-graph
  - model-gear/build-plugin
  - model-gear/compile
  - model-gear/run-engine
  - model-gear/measure
  - model-gear/evaluate
  - model-gear/profile-engine
  - model-gear/profile-kernels
---

# The Model Gear: a model that is fast enough on the device

A KHAI op is one step from a checkpoint to a measured engine: a `khai-op <name>` command in a Docker image that reads
files, writes one `--output` folder and prints its result as JSON. There is no workflow: you choose the ops, their
order and their parameters. Each op is a skill in the folder of this one, `model-gear/compile` is `compile/SKILL.md`:
**read it before the first use of the op.** So are the pages that teach how to write a plugin or read a profile ("What
to know", below).

**Goal:** the user's model runs on the user's device within the **latency budget** (ms or FPS), and its accuracy stays
within the **accuracy limit** against the original checkpoint.
**Your work:** build a baseline, then close the gap to the budget with the loop of section 5. No optimization is
bundled: find each one from your own profile and the model's source code, and write the kernels and graph edits
yourself.

**Assume there is no internet.** The containers run without a network. All you need is in this folder, in the two
images (headers, NVIDIA's sample code, the profilers' guides) and on the device. Do not plan a step that downloads
something.

**Use only:** this skill, the two images, the paths the user gave, and your own work folders (`$WORK`, and `$REMOTE`
on the device). Other folders on both machines, those beside yours in `runs/` too, may hold earlier results of the
same task: do not open them, unless the user asks you to continue one. If you saw one anyway, say so in the report.

## 1. What the user gives

| Input | Needed | If it is missing |
|---|---|---|
| Model name, or a model definition | yes | Ask |
| Checkpoint (PyTorch) | yes | Ask |
| Dataset with ground truth | yes | Ask. Without ground truth you can only compare with the original model's outputs: a weaker check, say so |
| Device, and how to reach it | yes | Ask |
| Budget: ms, or FPS (ms = 1000 / FPS) | yes | Ask |
| Accuracy limit | no | [references/models/](references/models/) has a page for the model: its limits. Else the `gate` of the task ([evaluate](evaluate/SKILL.md)). Else choose one for the task's main metric, about 1 % of its value |
| Input resolution, batch | no | The model's export defaults, batch 1 |
| Calibration data | no | A part of the dataset that is not used for scoring |

Before the first op, write down in a few lines: the values above, those you assumed marked as assumed, and what you
found about the model (below). Ask the user only for what is missing **and** needed; with the rest, go on.

**Is the model known to KHAI?** `$PT khai-op list` prints the built-in models: use `--model <id>` in the ops. Look for
the name with other spelling too (`Fast-FoundationStereo` is `fast-foundation-stereo`). When it is not there:

- The user gave a model definition: a *pack* makes it usable, a folder with `manifest.json` and `pack.py`. Write one
  in `$WORK/pack` from the template in the image (see section 3) and use `--pack` instead of `--model`.
- Only an ONNX file: no op imports one today, and `export.json` must not be written by hand. Tell the user.
- Only weights: nothing can be exported without the definition. Ask for it.

## The ops

The command of an op has `_` where its skill has `-`: `khai-op edit_graph` is `model-gear/edit-graph`.

| Op | Does | Image, machine | Reads | Writes |
|---|---|---|---|---|
| [export](export/SKILL.md) | Checkpoint to ONNX | PyTorch, x86 | checkpoint, config | export folder |
| [quantize](quantize/SKILL.md) | FP16, INT8 or FP8 per layer | PyTorch, x86 (GPU for INT8, FP8) | export folder, samples | export folder |
| [edit-graph](edit-graph/SKILL.md) | Changes the ONNX graph with a Python script | PyTorch, x86 | export folder, script | export folder |
| [build-plugin](build-plugin/SKILL.md) | CUDA sources to a TensorRT plugin library | deploy, device | `.cu` files | `libplugins.so` |
| [compile](compile/SKILL.md) | ONNX to a TensorRT engine | deploy, device | export folder, plugin libraries | engine folder |
| [run-engine](run-engine/SKILL.md) | Runs the engine on input tensors, keeps the outputs | deploy, device | engine folder, samples | run folder |
| [measure](measure/SKILL.md) | Latency (median, p95, p99), memory, clocks | deploy, device | engine folder | `measure.json` |
| [evaluate](evaluate/SKILL.md) | Accuracy, of a checkpoint or of a run; gates | checkpoint: PyTorch; run: either | run folder, ground truth, reference | `evaluate.json` |
| [profile-engine](profile-engine/SKILL.md) | GPU time per layer and stage (nsys) | deploy, device | engine folder | `profile.json`, trace |
| [profile-kernels](profile-kernels/SKILL.md) | Hardware counters of a layer's kernels (ncu) | deploy, device | engine folder, layer names | `profile_kernels.json`, trace |

An **export folder** has `export.json` and the ONNX graphs. `export`, `quantize` and `edit_graph` all write one, so
each can follow another, and `compile` takes any of them. An **engine folder** is `compile`'s output, plugin libraries
included.

## What to know

Knowledge for any model, not ops. Read the page you need, not all of them.

| You want to | Read |
|---|---|
| Know which versions you write for, or move to another Jetson | [platforms](platforms/SKILL.md): **first, always** |
| Find where an engine's time goes, and what is worth changing | [nsys](nsys/SKILL.md) |
| Know why one kernel is slow | [ncu](ncu/SKILL.md) |
| Know what a block computes, with or without the model's code | [read-model](read-model/SKILL.md) |
| Write, build, check or debug a plugin | [tensorrt](tensorrt/SKILL.md) |
| Write a fast kernel | [cuda](cuda/SKILL.md) |

**Do not guess.** Interfaces, flags and metric names change between versions. The images hold the matching sources,
offline; `bin/khai-deploy bash -c "grep -n … <file>"` reads them:

| Look for | In the Thor image | In the Orin image |
|---|---|---|
| Plugin interface, commented | `/usr/include/aarch64-linux-gnu/NvInferRuntime.h`, `NvInferPluginBase.h` | `NvInferRuntime.h` there |
| NVIDIA's own plugins | `/workspace/tensorrt/oss/plugin/`. Not its `*Legacy*` files: they use the old interface | none; one sample |
| A small V3 sample | `/workspace/tensorrt/oss/samples/sampleNonZeroPlugin/` | `/usr/src/tensorrt/samples/sampleNonZeroPlugin/` |
| ncu guide (HTML) | `/opt/nvidia/nsight-compute/2026.1.0/docs/ProfilingGuide/` | `/opt/nvidia/nsight-compute/2024.3.1/docs/ProfilingGuide/` |

In these pages, "measured" and "verified" mean tried on an AGX Thor on 2026-12-29; everything else says where it is
from.

## Contracts all ops share

- **Result.** The last JSON on stdout, also saved in `--output` as `<op>.json` (`export` and the checkpoint form of
  `evaluate`: `result.json`; `build_plugin`: `build.json`). Logs and the reason of a failure go to stderr.
- **Exit code.** 0: the op ran. 2: invalid arguments. 3: not implemented. 20: any other failure. A gate or guard that
  does not hold is **not** a failure: read `holds` in the result.
- **Provenance.** Files are named with their SHA-256, and the next op checks them. Do not edit `model.onnx` or
  `export.json` by hand: use `edit_graph`.
- **Parameters.** `--param NAME=VALUE` (VALUE is JSON or plain text) goes over `--params FILE`, which goes over KHAI's
  defaults. `khai-op <op> --help` lists the options (`export` and `evaluate` want `--model <id>` before `--help`).
- **Output folders.** Use a new `--output` for every run, so that no result is overwritten.
- **Where an engine runs.** Only on the GPU type and TensorRT version that built it. Build and time on the device.

## 2. Machines and settings

| What | Where |
|---|---|
| x86 machine (this one) | Docker, NVIDIA GPUs |
| PyTorch image, x86 | `ghcr.io/nvidia-tao/khai-pytorch:khai-20261230-int8`, for every model. It can calibrate INT8; the tags without `int8` cannot |
| The device | As the user says, e.g. `ssh thor`. Its GPU, versions and limits: [platforms](platforms/SKILL.md) |
| Deploy image, on the device | AGX Thor: `ghcr.io/nvidia-tao/khai-deploy:khai-20261230-arm64`. For another board there is none yet: see that page, and tell the user |

```bash
export SKILL=<the folder of this file>            # .../skills/model-gear
PT=$SKILL/scripts/bin/khai-pt
export WORK=$PWD/runs/<name>                      # new for each task; /work in the container
export CHECKPOINT=<the user's checkpoint file>    # /checkpoint/<file name> in the container
export DATA=<the user's dataset folder>           # /data in the container
export DEVICE=<ssh name>; REMOTE=khai-runs/<name> # your work folder on the device, below its home folder
MODEL=<id of khai-op list>; CKPT=/checkpoint/$(basename $CHECKPOINT)

docker image inspect $(sed -n 's/^  pytorch_int8: //p' $SKILL/SKILL.md) --format '{{.Created}}'
ssh $DEVICE docker image inspect $(sed -n 's/^  deploy_jetson: //p' $SKILL/SKILL.md) --format '{{.Created}}'
```

The front matter of this file has the exact addresses (`images`), and the two scripts below use the same ones. An
image is missing: ask the user before you download it (`docker pull <address>`; about 9 GB for the PyTorch image, no
login needed). To use another image, set `KHAI_PYTORCH_IMAGE` or `KHAI_DEPLOY_IMAGE`. In [scripts/bin](scripts/bin/),
`khai-pt` and `khai-deploy` run a command in either image (read their headers). Edit scripts and CUDA sources are
yours to write: `$WORK/edits/`, `$WORK/plugin/`.

## 3. Know the model

First look for a page of the model in [references/models/](references/models/): inputs, preprocessing, limits and
baseline numbers that were verified. There is none: find the same facts yourself.

**The source code is in the PyTorch image**, as readable Python; no repository is needed. **Read it before you decide
what to change.** Below `/usr/local/lib/python3.12/dist-packages/`:

| Path | Holds |
|---|---|
| `khai_pytorch/ops/models/<name>/` | One folder per model: `model/` (the network), `scripts/export.py` (what the exported graph contains), `dataloader/` (preprocessing), `pack.py`. A small pack can build on another's folder: read its `pack.py` first |
| `khai_pytorch/config/models/<name>/`, or `khai/core/cv/config/models/<name>/` | The model's settings: `model.py` (fields, types), `experiment.yaml` (defaults) |
| `khai/core/cv/catalog/tasks/` | The tasks: row format, metrics, their direction and gate |
| `khai_pytorch/ops/models/_template/` | A template of a pack, for a new model |

```bash
P=/usr/local/lib/python3.12/dist-packages
GPU=none $PT khai-op list
GPU=none $PT cat $P/khai_pytorch/ops/models/<name>/pack.py
GPU=none $PT cp -r $P/khai_pytorch/ops/models/<name> /work/model_source     # a copy to read and search
```

Note while you read: the inputs (names, shapes, value range, normalization in the graph or not); the outputs and their
unit; the main parts of `forward`, in order; **loops**, and whether their passes share weights; volumes, attention and
sampling, with their sizes; what only training needs; the model's **working range** (largest disparity, number of
objects, …), which stays fixed; which settings change the graph without changing the shape of any weight.

- Node names in the ONNX graph follow the modules: `/model/<module>/…` is `self.<module>` of the network. So a layer's
  `nodes` in `profile.json` lead to the code.
- `$PT python3 script.py` can import the modules, to run one block as the reference of a kernel. What a block
  computes, and how to cut it out of the graph: [read-model](read-model/SKILL.md).
- Only read the source in the image. What you change is the model's settings, the graph, plugins and build settings.

## 4. The baseline

The original checkpoint with its default settings, at the user's resolution, in FP16. It says how far the budget is.

**On x86.** Prepare the data as [references/data.md](references/data.md) says: `data/samples` (inputs), `data/eval`
(ground truth), `data/calibration`. `config.json` has the resolution and batch ([export](export/SKILL.md)).

```bash
$PT khai-op export --model $MODEL --checkpoint $CKPT --config config.json --output export
$PT khai-op evaluate --model $MODEL --checkpoint $CKPT --data data/eval/rows.jsonl \
    --images data/eval/images --output reference
ssh $DEVICE "mkdir -p $REMOTE/assets"
rsync -a $SKILL/scripts/bin $WORK/export $WORK/reference $WORK/data/samples $WORK/data/eval $DEVICE:$REMOTE/
rsync -a $SKILL/{tensorrt,nsys,platforms}/scripts/ $DEVICE:$REMOTE/assets/     # the examples and tools of these pages
```

These steps do not depend on each other, except for the data: run them side by side. `reference` is the accuracy of
the unchanged model: **every later engine is judged against it.**

**On the device**, in `~/$REMOTE`:

```bash
D=bin/khai-deploy
$D khai-op compile --exported export --param optimization_level=5 --output engine              # minutes: in the background
$D khai-op run_engine --compiled engine --samples samples --output run
for i in 1 2 3; do $D khai-op measure --compiled engine --param timed_runs=1000 --output measure_$i; done
$D khai-op evaluate --outputs run --task <task id> --data eval/rows.jsonl --images eval/images \
    --reference reference --gate <metric>=<limit> --output score
$D khai-op profile_engine --compiled engine --output profile
```

The graph is FP32; `compile`'s default `build_mode=fp16` lets TensorRT run its layers in FP16. Start a long `compile`
with `nohup … &` and wait for its end. Run one GPU program at a time on the device; look at `docker ps` there first.

**Check the baseline before you go on.** `reference` must be near the accuracy the model is known for, and the
engine's gate must hold. If not, the data or the preprocessing is wrong, or FP16 is: find out which, and optimize
nothing before that.

## 5. Making it faster

1. `profile_engine`: which layers and modules take the time. `profile_kernels` on one to three of them: what limits
   them.
2. Read the source code of those modules, and say why they are slow.
3. Bound the gain: a block of `t` ms can give at most `t`. Compare the sum of what is possible with the gap to the
   budget: it tells whether settings and graph edits can be enough, or a custom kernel is needed.
4. Compare the operations and bytes the block needs ([read-model](read-model/SKILL.md)) with what its kernels do
   ([ncu](ncu/SKILL.md)): a large difference is waste. Choose **one** change that removes it:

   | Kind | Op | Accuracy |
   |---|---|---|
   | A build setting | `compile` | Same, or nearly |
   | Another graph with equal mathematics | `edit_graph` | Same up to rounding |
   | A custom kernel for a block | `build_plugin`, `edit_graph` | Same up to rounding |
   | Another precision for some layers | `quantize` | Can drop |
   | Another setting of the model, if section 6 allows it | `export` | Can drop |

   Prefer the largest gain for the least risk. Changes that keep the mathematics do not use up the accuracy limit. A
   plugin passes `check_plugin.py` before it goes into the graph. Fast alone, it can still make the engine slower: it
   stops TensorRT from fusing across it, and can add layout conversions around it.
5. Rebuild only what depends on it. Pass `--timing-cache <old engine>/timing_cache.bin` to `compile`.
6. `measure` old and new in turn, three times each.
7. `run_engine` and `evaluate` with the gates, against `reference`. Keep the change only when it is faster **and** the
   gates hold. Never compare with the previous engine only: small losses add up unseen.
8. Write down the change, both latencies, the gates and the decision, failed attempts too. Go back to 1.

**Stop** when the budget is met with some margin (the slowest median you saw, not the best) or no change you can
justify is left. In the second case report how far you came and what stands in the way: that is a valid result.

## 6. What you may change, and what is fixed

### Fixed: the task and the way it is measured

The comparison with the baseline means something only when both do the same task and are measured the same way. **Do
not change any of this without the user's agreement, not even as a trial:** ask first, and go on with other changes
while you wait.

| Fixed | That is |
|---|---|
| What the model can do | Input resolution and batch; inputs, outputs and their meaning; the classes; the **working range**: maximum disparity or depth, search range, maximum number of objects, sequence length, context size |
| The checkpoint | The user's file. No training, no other weights |
| The data | The dataset, the scored samples, the ground truth, the preprocessing, masks and the range of valid ground truth |
| The accuracy measure | The metrics and their definition, thresholds, the scoring options, the limits, and the reference: the original checkpoint with its original settings |
| The latency measure | What is timed, `timed_runs`, `cuda_graph`, the clocks and the power mode; the budget |

- **A passed gate does not permit such a change.** The gate sees only what the dataset contains. Example: a stereo
  model searches disparities up to 192 px and the scenes reach 92 px. Cut to 128 px, the model passes the gate, and
  its error may even fall, but it now fails on every close object. That is another model for an easier task, not a
  faster one.
- Test before a change: *is there a valid input that the original handles and the new one cannot, by design?* Yes: it
  is fixed.
- Never compare numbers from different data, masks, metrics or settings, and never loosen a gate to make a change
  pass.
- You think that such a change is worth it: name it in the report as a proposal, with what the model would lose.

### Allowed: settings that only spend less work on the same task

You may change settings of the model that need **no training**, as long as every key of the checkpoint still loads and
the final engine keeps the accuracy limit against `reference`. Find the values yourself. What to look for:

| Look for | Examples | What to know |
|---|---|---|
| A loop whose passes share weights | RNN, GRU or LSTM updates that refine one result, iterative refinement, sampling steps | Fewer passes need no other checkpoint. The cost per pass is constant, the loss grows with each pass taken away: try each number. Not the steps over a sequence: their number is the input's length |
| Repeated stages with an output of their own | Decoder layers trained with an output head each, cascades, early exits | The last ones can be left out when an earlier head gives the full result, if the model's settings support it |
| Internal candidates | Queries or proposals before the final selection | Only inside the network. The number of results the user can get stays the same |
| Outputs nobody uses | Auxiliary heads, training outputs, intermediate predictions | Leaving them out is free. The user's outputs stay |
| Work repeated or done for convenience | The same value computed in every pass, conversions back and forth | Free when the output stays the same |

- **Test cheaply first.** `evaluate` on the checkpoint with another `--config` takes seconds on x86: sweep the values
  there, and build engines only for those that pass. An engine in FP16 with plugins loses a little more: keep a
  margin.
- **One setting at a time**, then the combination: losses add up.
- Do not touch settings that change the shape of a weight: the checkpoint would not load.

## 7. In KHAI

Every op has a step card (`skill.yaml`). KHAI runs them as Jobs, with the same methods, params and results as the
commands on these pages. Only `evaluate` is a command there too, and scores engines, not checkpoints. The front matter
of this file lists the cards under `steps` and the images under `images`. There is no ready `workflow.yaml`, on
purpose: the ops and their order follow from the profile of the model, so the agent chooses them.

- **Wiring.** `graphs` goes from `model-gear/export`, `model-gear/quantize` or `model-gear/edit-graph` to the next one
  or to `model-gear/compile`, `library` from `model-gear/build-plugin` to `model-gear/compile`, and `engine` from
  `model-gear/compile` to the ops that run it. `outputs` goes from `model-gear/run-engine` to `model-gear/evaluate`.
- **Where it runs.** `pytorch_int8` steps on any x86 worker with a GPU. `deploy_jetson` steps only on a worker with the GPU
  of the deployment.
- **The images** in the front matter have these ops: `pytorch_int8` is x86 with INT8 calibration, `deploy_jetson` is arm64
  for AGX Thor. They have names of their own, because KHAI wants one address for each name in all gears, and the
  `pytorch` and `deploy` of the other gears are images without these ops.
- **Plans.** The planner does not put this gear into a plan by itself: it has neither a `gear.py` nor a ready file.
- **What no card does:** make the reference of the original checkpoint (`model-gear/evaluate` says how to get it), and
  write scripts and plugin sources.
- Sections 1 and 4 to 6 count here too, above all what is fixed.

## 8. The report

- The budget, the baseline and the final engine: median of each run, p99, FPS, clock and power mode. Measured in turn.
- The accuracy of the checkpoint, the baseline and the final engine; the limit; whether each gate held. The number of
  samples.
- Every change: what, why, gain in ms, loss in accuracy, kept or not. Each changed model setting, and what it costs in
  general.
- A line that says that nothing of the fixed list in section 6 was changed, or what was and when the user agreed.
- What you assumed, what was not tested, and what missed the goal. The range the data covers, if it is smaller than
  the model's.
- The path of the final engine folder on the device, and the commands to run it again.
