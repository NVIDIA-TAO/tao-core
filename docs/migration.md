# Where the CV code in `khai/` came from

The CV parts of this package were written in three repositories and are mapped here and into the
TAO gear repositories. The code was moved and renamed; behaviour is unchanged.

**This page is history.** Since then the [workflow engine](harness/workflow-engine.md) has taken the place of the gear
sessions and their runner. `khai/harness/cv/runner/`, `loop/`, `execution/`, the gear sessions and `khai/harness/runs/`
are deleted. The rules of the gears and of their steps are now in the folders of their skills in `khai/skills/`, beside the step
cards that describe the steps.

| Source | Commit |
|---|---|
| khai-core, `src/khai_core/cv/` | `e01007e` |
| khai-harness, `src/khai_harness/cv/` | `9be804b` |
| khai-cv, `src/khai_cv/` | `120c0ee` |
| The HPO gear (branch `dev/tilam-khai-245-hpo-gear`) | khai-core `1df2c6b`, khai-harness `7d95c98`, khai-cv `774c068` |

## What is in this repository

| Folder | Holds | From |
|---|---|---|
| `khai/core/cv/` | CV contracts, names, the configuration declaration (`ConfigSpec`) and its loaders, task profiles, the workflow and step loaders | khai-core `src/khai_core/cv/` |
| `khai/harness/cv/` | Agent-side CV code: planning, the loop, the gear session, the workflow engine, the common step builders and every gear's rules (`runner/gears/`: `data_gear`, `hpo_gear`, `model_gear` with its deployment steps) | khai-harness `src/khai_harness/cv/`; the gear rules back from tao-data-services, tao-automl, tao-pytorch and tao-deploy |
| `khai/op/` | The op service behind `khai-op`: the Job runner, the model interface, and each task's dataset format and scorer | khai-cv `src/khai_cv/core/`, `loader.py`, `tasks/` |
| `khai/tests/core/`, `khai/tests/harness/cv/`, `khai/tests/op/` | The tests of the three folders; they need no gear package | the same repositories' tests |
| `khai/tests/system/` | Tests that need every gear package installed and run real Jobs | khai-harness and khai-cv tests |
| `khai/tests/checks/` | Checks of the layout: no gear repository's source importing another's package, no gear package named in this repository | new |

## What went to the gear repositories

| Code | Repository and folder |
|---|---|
| Model configurations (except siglip2-pas), their catalog entries and building blocks; model packs, trainers, distillation, NAS, quantization, measurement of the PyTorch model (`measure.local_gpu`) | tao-pytorch, `khai_pytorch/` |
| Data methods, dataset importers, mining, gap analysis, dataset services | tao-data-services, `khai_data_services/` |
| The compile method and the engine measure methods (`measure.trt_latency`, the default, and `measure.trt_accuracy`) | tao-deploy, `khai_deploy/` |

A gear repository holds operations only and is found through the `khai.stacks` entry-point group
(in the operation containers); nothing here imports one. The gear rules moved back: every gear's
steps and decisions (the data gear's, the HPO gear's search, the model gear's compression and
deployment steps) are `khai.harness.cv.runner.gears`, and no `khai.gears` entry point is read, so
the host plans, builds and dispatches every workflow with khai alone.

The model configurations are moving back: `siglip2-pas` (its catalog entry, typed defaults and
recipe) is khai's own built-in model in `khai/core/cv/config/models/`, beside a copy of
tao-pytorch's `siglip2` (its sections, catalog entry and recipe; not enabled) and the `common/`
building blocks it extends, and khai no longer reads the `khai.config` entry point tao-pytorch
published. tao-pytorch's other model configurations are not declared until they move here.

## Names

| Before | Now |
|---|---|
| `khai_core.cv` | `khai.core.cv` |
| `khai_harness.cv` | `khai.harness.cv` |
| `khai_cv` (the op service part) | `khai.op` |
| Distributions `khai-core`, `khai-harness`, `khai-cv` | `khai`, with the extra `op` for op images; `khai-op` is its script |
