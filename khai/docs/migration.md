# Where the CV code in `khai/` came from

The CV parts of this package were written in three repositories and are mapped here and into the
TAO gear repositories. The code was moved and renamed; behaviour is unchanged.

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
| `khai/harness/cv/` | Agent-side CV code: planning, the loop, the gear session, the workflow engine, the common step builders | khai-harness `src/khai_harness/cv/` |
| `khai/op/` | The op service behind `khai-op`: the Job runner, the model interface, and each task's dataset format and scorer | khai-cv `src/khai_cv/core/`, `loader.py`, `tasks/` |
| `khai/tests/core/`, `khai/tests/harness/cv/`, `khai/tests/op/` | The tests of the three folders; they need no gear package | the same repositories' tests |
| `khai/tests/system/` | Tests that need every gear package installed and run real Jobs | khai-harness and khai-cv tests |
| `khai/tests/checks/` | Checks of the layout: module ownership, imports at module top, no gear package named in this repository | new |

## What went to the gear repositories

| Code | Repository and folder |
|---|---|
| Model configurations, their catalog entries and building blocks; model packs, trainers, distillation, NAS, quantization, measurement; the model gear's steps and decisions | tao-pytorch, `khai_pytorch/` |
| Data methods, dataset importers, mining, gap analysis, dataset services; the data gear's steps and decisions | tao-data-services, `khai_data_services/` |
| The compile method and the deployment steps of the model gear | tao-deploy, `khai_deploy/` |
| The HPO gear's search (sampler, proposer, step) | tao-automl, `khai_automl/` |

A gear repository is found through the entry-point groups `khai.gears`, `khai.stacks` and
`khai.config`; nothing here imports one.

## Names

| Before | Now |
|---|---|
| `khai_core.cv` | `khai.core.cv` |
| `khai_harness.cv` | `khai.harness.cv` |
| `khai_cv` (the op service part) | `khai.op` |
| Distributions `khai-core`, `khai-harness`, `khai-cv` | `khai`, with the extra `op` for op images; `khai-op` is its script |
