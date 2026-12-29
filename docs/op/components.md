# Component map

Where each piece of the operation package lives. Why it is built this way: [decisions](decisions.md); how it plugs into the other repositories: [integration gaps](integration-gaps.md).

## `khai.op` (`src/khai.op/`)

```
loader.py      read shared model/task metadata; find, validate and load worker packs
components/    the DEFT base classes and the annotation-row file helpers (data.py); a model's
               DataModule/SampleDataset/Evaluator are the model stack's (``khai_pytorch.ops.components``)
jobs/          the Job machinery (invoke, binding, packs, tasks, operations)
methods/       shared method bases (measure)
_data/         the data stack's interim folder (methods, importers, components, services, mining)
_deploy/       the deploy stack's interim folder (methods/compile)
plugins.py     the stack plug-ins: StackPlugin (operations, packs_root, config, shared_sources, register()) and the
               khai.stacks entry points that load them; KHAI_STACK selects the active ones
  base.py          ModelPack: the class a pack's pack.py subclasses
  components/      base classes a model subclasses: DataModule, Inferencer, Evaluator, Trainer, DataEnhancer,
                   Exporter (ONNX export, export.json) — the model stack's own (``khai_pytorch.ops.components``)
  lightning/       the Trainer's loop on PyTorch Lightning: module (KhaiLightningModule), data (default loader),
                   training (fit: pl.Trainer, resume.ckpt, model.pth), loggers (W&B), launch / rank (torchrun ranks
                   under the Job, progress relay); see training.md
  flows.py         the model's own operations, one flow each (FLOWS), incl. infer and export
  runtime/         what a Job runs: jobs (staged artifacts, binding, component), services (dataset services),
                   operations, mining, pool, tasks, packs
  container.py     the operation container: khai-op run · idle · check · describe (incl. khai.core / CV
                   contract versions and the manifest of every model); per-Job folders, progress.jsonl, cooperative cancel and deadline
  resolved.py      the Job's decision values (options.methods / embedding_space / pool / datasets, scoring): the only
                   place the worker reads them; a missing one fails the Job, there is no default
  cli.py           khai-op · scripts.py: the per-operation command lines every pack shares
  datasets.py      the reading half of dataset snapshots: formats, indexing, materializing, rows/embeddings
                   (the data stack's services — probe, profile, snapshot, the checks — are ``khai_data_services.ops.services``)
  registry.py      gear-module methods by name (@register, get, methods, describe)
  environment.py   module versions and device probe (worker-local settings: read from the image's defaults lazily)
_data/methods/ gap_analysis · mining · augment · synthetic · auto_labeling · verify
               each <module>/base.py is the interface, each <module>/<method>.py one method registered by name
tasks/         <category>/<name>/: evaluation.py (the shared Task); common.py: shared math
               (the task's gap analyzer is the data stack's: ``khai_data_services.ops.tasks``)
datasets/      importers per source format (coco_panoptic: panoptic releases as semantic-segmentation roles)
models/        one folder per model family (see PACKS.md); backbones/ shared; _template/ to copy
```

**One home per thing.**
- **Mining:** `_data/methods/mining/base.py` defines the method interface and local array buffers; `knn_embedding.py` and `hybrid.py` implement registered strategies, with common uncertainty, eligibility and vector functions. The model stack's `scripts/mining.py` composes the shared strategies with model inference; `utils/mining_scoring.py` scores prompts. Public records and params belong to khai.core. See [mining](mining.md) for APIs and integration limits.
- **Decision values:** resolved by the host with `khai.core.cv.resolved`, read on the worker (`resolved.py`); see [decisions](decisions.md#the-worker-decides-nothing-from-defaults-the-host-resolves-every-value-into-the-job).
- **Operations:** a flow (`flows.FLOWS`) or a gear module (`khai.core.cv.vocab.OPERATION_MODULE`); `tests/unit/packs/test_contract.py` checks the mapping.

**Status.** `knn_embedding` remains the default. `hybrid_mining` is opt-in and supported by the native SigLIP2/PAS mine flow and prepared-array API; the host artifact selector still uses KNN inputs. `measure.local_gpu`, `quantize.ptq_fp16`, `quantize.ptq_int8` (ModelOpt) and `quantize.mixed_precision` (with `keep_fp16`; no sensitivity search yet) are built in the model stack (tao-pytorch). The deploy stack (tao-deploy) registers `compile.tensorrt`, `measure.trt_latency` (the default measure method) and `measure.trt_accuracy`, skeletons until their engine builder and runner land; `measure.local_gpu` runs only when chosen. Other gear-module methods are registered skeletons whose `run` raises `not_implemented`.
- **Commands and exports for the gears:** `khai/op/commands.py` is what every operation command of a gear shares (options, method and params, files staged and written), `khai/op/exported.py` lays out the export a Job reads.
- **Quantization and export (model stack, tao-pytorch):** `khai_pytorch/ops/methods/quantize/base.py` is the Job every quantize method shares (load, calibration samples, save, `Quantized` result); `khai_pytorch/ops/quantization.py` is the quantized-checkpoint file that `ModelPack.load` restores on `build_architecture`; `khai_pytorch/ops/methods/packs.py` opens a request's pack and its datasets for any model-gear method; `ExportOp` (`export.<model>`, a binding operation: `vocab.BINDING_OPERATIONS`) stores `export.json` and its files, the runtime's `ModelOperation.run_provenance` its provenance.

Gap analysis runs through the data stack's `khai_data_services.ops` (the task analyzers under `ops/tasks/`, the `TaskAnalyzer` component under `ops/analysis.py`), pseudo-labelling through `flows`.

**SigLIP2/PAS.** `models/siglip2/` owns the shared image/text runtime: paired
preprocessing and sampling, contrastive/PAS objectives, LoRA, the trainer hooks
(validation, periodic/top-K weights, resume compatibility) on the core Lightning
trainer, and the fixed-resolution ONNX graphs of the core `Exporter`. `models/siglip2_pas/pack.py`
inherits those components using PAS configuration. PAS keeps only its catalog
entry point, documentation and license files; callers import shared code directly
from `siglip2/` and select PAS through `--model siglip2-pas`. Base SigLIP2 never imports PAS.

Only PAS is a built-in model: its catalog entry, Python defaults, schema and YAML recipe live in
khai's `khai/core/cv/config/models/siglip2_pas/`, and its `default_config.ExperimentConfig`
composes the SigLIP2 sections of `khai/core/cv/config/models/siglip2/` and the shared types in
`khai/core/cv/config/common/`. Base SigLIP2's folder (a copy of tao-pytorch's
`khai_pytorch/config/models/siglip2/`, with its catalog entry and recipe) is not enabled, so the
worker serves the PAS pack only; the PAS pack's layout check still finds the shared code in the
`siglip2/` pack folder. The
worker loader composes and validates these inputs before model execution. Checkpoint/embedding
format versions belong to the worker implementation.

Standalone experiments use the same `pack_config` resolution as `khai-op`,
including defaults for partial dataset entries. Runtime checks handle staged
assets, device availability and relationships between settings; scalar bounds and
allowed values come from the core schema.

The registered DEFT evaluator retains identity relevance. Standalone
`scripts/experiment.py` additionally runs paired-caption/PAS evaluation and
image/text experiments. Text-query task registration, NAS and GPU qualification
remain pending. See the SigLIP2 runtime guide and the PAS metadata guide in the model stack's
pack READMEs (tao-pytorch).

## Adding things

| You add | Touch |
|---|---|
| A model | its folder under `models/` and its manifest in khai.core: [PACKS.md](PACKS.md#add-a-model) |
| A task | its profile in khai.core and `tasks/<category>/<name>/`: [PACKS.md](PACKS.md#add-a-task) |
| A method | khai.core: the name (`vocab.Method`), its params model (`cv/schema/methods/<module>.py`, `PARAMS`) and values (`cv/defaults.py` `methods.<module>`). Here: `<gear>/<module>/<method>.py` (`@register(Method.X)`, `requires`, `run`), its import in `<module>/__init__.py`, a test |
| A module (rare) | `vocab.Module`, `MODULE_GEAR`, `OPERATION_MODULE`, the request / result kind, then `base.py` and a first method |

Step types, workflows and decision rules (routing, NAS strategy, checker, fit ladder) are host-side: they live in khai.harness (`khai.harness.cv`). A request's `MethodSpec.params` override the method's defaults on the host, which sends the complete, validated params in the Job (`options.methods.<module>`); a method cannot register without a khai.core params contract.

## Outside this repository

The host (planning, the DEFT loop, decisions) is khai.harness's; WorkerService, the compute port, storage backends and the container lifecycle belong in khai-integrations; khai-apps composes and injects the providers. `deps/khai.core/` is the pinned khai.core snapshot, including `khai.core.cv`.

## Stacks plug in, not into the core

Each stack folder carries a `plugin.py` declaring a `StackPlugin`: its `operations`, its `packs_root` (the model
stack's built-in packs; `None` elsewhere), its `config` (the package with the configurations of these models;
`None` when khai has them itself), the `shared_sources` hashed into every binding's identity and a
`register()` that fills the runtime's dispatch tables — the native flows (`predict`, `evaluate`, `train`,
`infer`, `export`, `analyze`, `embed`, `mine`, `pseudo_label`), the dataset services (`probe`, `profile`,
`snapshot`, `check_disjoint`, `check_embeddings`) and the component providers a Job's `options.component` asks.
The runtime's own providers add analyze's task adapters and the pack-backed method components. `KHAI_STACK`
limits the active plug-ins; `plugins.registries()` builds the tables once per process. `lint-imports` enforces
that the runtime core never imports a stack.
