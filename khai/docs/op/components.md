# Component map

Where each piece of the operation package lives. Why it is built this way: [decisions](decisions.md); how it plugs into the other repositories: [integration gaps](integration-gaps.md).

## `khai.op` (`src/khai.op/`)

```
loader.py      read shared model/task metadata; find, validate and load worker packs
components/    the DEFT base classes and the annotation-row file helpers (data.py); a model's
               DataModule/SampleDataset/Evaluator/Embedder are the model stack's
               (``khai_pytorch.ops.components``)
mining.py      the mining scores a model stack's score writes and a model-free select reads
embeddings.py  the khai/embeddings@1 files (matrix, ids, metadata): what embed writes, mine reads and a dataset keeps
jobs/          the Job machinery (invoke, binding, packs, tasks, operations)
methods/       shared method bases (measure)
_data/         the data stack's interim folder (methods, importers, components, services, mining)
_deploy/       the deploy stack's interim folder (methods/compile)
plugins.py     the stack plug-ins: StackPlugin (operations, packs_root, register()) and the
               khai.stacks entry points that load them; KHAI_STACK selects the active ones,
               KHAI_DECLARES the one whose gear declarations the image describes
decisions.py   a gear's decisions in its image: Decision (component, point, input/output schemas, decide),
               DecisionCall (input, answer, ask), the DecisionTable a plug-in fills (Registries.decisions; a
               component registers once) and decide(): the flow of a Job whose operation is decide
  base.py          ModelPack: the class a pack's pack.py subclasses
  components/      base classes a model subclasses: DataModule, Inferencer, Evaluator, Trainer, Embedder,
                   Exporter (ONNX export, export.json) — the model stack's own (``khai_pytorch.ops.components``)
  lightning/       the Trainer's loop on PyTorch Lightning: module (KhaiLightningModule), data (default loader),
                   training (fit: pl.Trainer, resume.ckpt, model.pth), loggers (W&B), launch / rank (torchrun ranks
                   under the Job, progress relay); see training.md
  flows.py         the model's own operations, one flow each (FLOWS), incl. infer and export
  runtime/         what a Job runs: jobs (staged artifacts, binding, component), services (dataset services),
                   operations, mining, pool, tasks, packs
  container.py     the operation container: khai-op run · idle · check · describe (incl. khai.core / CV
                   contract versions); per-Job folders, progress.jsonl, cooperative cancel and deadline;
                   `KHAI_IMAGE_DIGEST`, set by the host when it creates the container, is reported as
                   `image` in Job results and the `idle` ready line (unset: no `image` key)
  resolved.py      the Job's decision values (options.methods / embedding_space / pool / datasets, scoring): the only
                   place the worker reads them; a missing one fails the Job, there is no default
  cli.py           khai-op · scripts.py: the per-operation command lines every pack shares
  datasets.py      the reading half of dataset snapshots: formats, indexing, materializing, rows/embeddings (columnar or per-row; to_columnar)
                   (the data stack's services — probe, profile, snapshot, the checks — are ``khai_data_services.ops.services``)
  mining.py        mining scores between the stacks: MiningBatch (in memory), write_scores / read_scores (its file
                   form: the mining-scores document beside two float32 .npy matrices) and eligible_ids (the
                   exclusion screen the scorer and the selection both apply)
  registry.py      gear-module methods by name (@register, get, methods, describe)
  environment.py   module versions and device probe (worker-local settings: read from the image's defaults lazily)
  scorer_bundle.py the declaring stack's scoring package shipped as a portable bundle
                   (khai.scorer-bundle.v1): build_bundle, the scorer_runtime this image reports,
                   load_scorer (code.py's in-memory BundleImporter) and evaluate_predictions —
                   the engine operation that scores a staged predictions file on any compatible
                   image; export-scorer writes the bundle document
  postprocess.py  the export.json ``postprocess`` vocabulary in numpy (sigmoid, softmax, argmax,
                  threshold, resize_to_source, l2_normalize, topk): apply_postprocess decodes a
                  graph's outputs into the prediction fields its ``carries`` task serializes —
                  no model code, so an engine runner and a parity check produce the same values
_data/methods/ gap_analysis · mining · augment · synthetic · auto_labeling · verify
               each <module>/base.py is the interface, each <module>/<method>.py one method registered by name
tasks/         <category>/<name>/: codec.py (its TaskCodec); contract.py/codec.py/codecs.py: the
               contract and codec layers; scorer.py: the Scorer interface a model stack implements;
               common.py: compat re-exports
               (the task's scorer is the model stack's, resolved from ``plugins.registries().scorers``;
               the task's gap analyzer is the data stack's, resolved from ``.analyzers``)
datasets/      importers per source format (coco_panoptic: panoptic releases as semantic-segmentation roles)
models/        one folder per model family (see PACKS.md); backbones/ shared; _template/ to copy
```

**One home per thing.**
- **Mining:** `_data/methods/mining/base.py` defines the method interface and local array buffers; `knn_embedding.py` and `hybrid.py` implement registered strategies, with common uncertainty, eligibility and vector functions. The model stack's `scripts/mining.py` composes the shared strategies with model inference; `utils/mining_scoring.py` scores prompts. Public records and params belong to khai.core. See [mining](mining.md) for APIs and integration limits.
- **Decision values:** resolved by the host with `khai.core.cv.resolved`, read on the worker (`resolved.py`); see [decisions](decisions.md#the-worker-decides-nothing-from-defaults-the-host-resolves-every-value-into-the-job).
- **Operations:** a flow (`flows.FLOWS`) or a gear module's methods: the module's base class says which operations its methods serve (`registry.Method.operations`, the home operation first), `registry.module_of(operation)` answers inside an image and `capabilities.stacks` / `capabilities.methods` carry it to the host (`Offers`). No table in `vocab.py` repeats it.
- **Scoring where the stack is not installed:** the declaring stack's `StackPlugin.scoring_package` builds one scorer bundle per process (`build_bundle`: the package's `.py` files sorted, self-imports relativized, entries `{task_id: "<module>:<qualname>"}`, `requires` from this image's `scorer_runtime`), published in describe under `capabilities.scoring` / `scorer_bundles` / `scorer_runtime`. `evaluate_predictions` — an engine-declared operation every image offers, like `run_code` — stages that bundle and the task contract read-only, verifies the bytes and that the bundle's `requires` satisfies this image's `scorer_runtime` (`compatible`: python major.minor equal, numpy spec, api major equal), imports the scorer in memory (`code.BundleImporter`, importing only stdlib, numpy, jsonschema and `khai.op.api`) and scores the staged `khai/predictions@1` file exactly as the declaring image's installed scorer would; its result carries the `metrics`, the `measurements` artifact and the `scorer` / `task_contract` digests as provenance.

**Status.** `knn_embedding` remains the default. `hybrid_mining` is opt-in and supported by the native SigLIP2/PAS mine flow and prepared-array API; the host artifact selector still uses KNN inputs. `measure.local_gpu`, `quantize.ptq_fp16`, `quantize.ptq_int8` (ModelOpt) and `quantize.mixed_precision` (with `keep_fp16`; no sensitivity search yet) are built in the model stack (tao-pytorch). The deploy stack (tao-deploy) registers `compile.tensorrt`, `measure.trt_latency` (the default measure method) and `measure.trt_accuracy`, skeletons until their engine builder and runner land; `measure.local_gpu` runs only when chosen. Other gear-module methods are registered skeletons whose `run` raises `not_implemented`.
- **Quantization and export (model stack, tao-pytorch):** `khai_pytorch/ops/methods/quantize/base.py` is the Job every quantize method shares (load, calibration samples, save, `Quantized` result); `khai_pytorch/ops/quantization.py` is the quantized-checkpoint file that `ModelPack.load` restores on `build_architecture`; `khai_pytorch/ops/methods/packs.py` opens a request's pack and its datasets for any model-gear method; `ExportOp` (`export.<model>`, a binding operation: `vocab.BINDING_OPERATIONS`) stores `export.json` and its files, the runtime's `ModelOperation.run_provenance` its provenance.

Gap analysis runs through the data stack's `khai_data_services.ops` (the task analyzers under `ops/tasks/`, the `TaskAnalyzer` component under `ops/analysis.py`), pseudo-labelling through its `ops/flows.py`: both read files a model stack saved (measurements, predictions), never a model.

**SigLIP2/PAS.** `models/siglip2/` owns the shared image/text runtime: paired
preprocessing and sampling, contrastive/PAS objectives, LoRA, the trainer hooks
(validation, periodic/top-K weights, resume compatibility) on the core Lightning
trainer, and the fixed-resolution ONNX graphs of the core `Exporter`. `models/siglip2_pas/pack.py`
inherits those components using PAS configuration. PAS keeps only its catalog
entry point, documentation and license files; callers import shared code directly
from `siglip2/` and select PAS through `--model siglip2-pas`. Base SigLIP2 never imports PAS.

The model configurations live in the model plug-in's `khai_pytorch.config.models`
(each model's `catalog.yaml`, Python defaults, schema and YAML recipe, with the
shared types in `khai_pytorch.config.common`); the worker loader composes and
validates these inputs before model execution. Checkpoint/embedding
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
| A method | `<gear>/<module>/<method>.py` (`@register("<name>")`: the name is the gear's own text, tao-khai lists none; `params_model`, `defaults`, `requires`, `run`), its import in `<module>/__init__.py`, a test. `describe()` reports the declared contract under `capabilities.methods`; the host validates a Job's `options.methods` against it. A method registered before it is built sets `built = False`: its entry says `built: false` and the host routes no Job to it |
| A decision | The gear repository: a pure function under `gear/decisions/` (JSON in, JSON out; imports `khai.core` and its own package), its input and output schemas, its `Decision` in the plug-in's `register()` (`tables.decisions.add(...)`), `Operation.DECIDE` in the plug-in's `operations` and its point in `gear/gear.yaml` `decisions:`. `describe()` reports it under `capabilities.gears.<name>.decisions` |
| A module (rare) | its `base.py` (`module`, `operations`: the operations its methods serve, the home one first), the request / result kind and a first method |

Step types, workflows and the engine's own rules (the KPI checker, the checkpoint choice) are host-side: they live in khai.harness (`khai.harness.cv`). A gear's decision rules (routing, iteration settings, NAS strategy, fit ladder, trial proposer) run in the gear's image as `decide` Jobs (`decisions.py`): the Job's `options` are a `DecideRequest` (`khai.core.cv.schema.decisions`: `component`, `input`, `answer`, `ask`, `point`), the result document a `DecideResult` (`{"decision", "reason"}` or `{"pending": {...}}`), written as an object that `result.json`'s `report` names; the host's rules under `khai.harness.cv.runner.steps.<gear>.decisions` stay until the engine sends those Jobs. A request's `MethodSpec.params` override the method's defaults on the host, which sends the complete, validated params in the Job (`options.methods.<module>`); a method cannot register without its declared params contract (`params_model` and `defaults`).

## Outside this repository

The host (planning, the DEFT loop, decisions) is khai.harness's; WorkerService, the compute port, storage backends and the container lifecycle belong in khai-integrations; khai-apps composes and injects the providers. `deps/khai.core/` is the pinned khai.core snapshot, including `khai.core.cv`.

## Stacks plug in, not into the core

Each stack folder carries a `plugin.py` declaring a `StackPlugin`: its `operations`, its `packs_root` (the model
stack's built-in packs; `None` elsewhere) and a
`register()` that fills the runtime's dispatch tables — the model stack's native flows on a pack (`predict`,
`evaluate`, `train`, `infer`, `export`, `embed`, `score`), the data stack's model-free services (`analyze`,
`mine`, `select`, `pseudo_label`, which read the files those flows save, and `probe`, `profile`, `snapshot`,
`check_disjoint`, `check_embeddings`) and the component providers a Job's `options.component` asks. No stack
imports another: they exchange files (`khai.op.mining`, `khai.op.embeddings`).
The runtime's own providers add analyze's task adapters and the pack-backed method components. `KHAI_STACK`
limits the active plug-ins and `KHAI_DECLARES` names the one whose gear declarations `describe()` publishes
(`plugins.declaring()`); `plugins.registries()` builds the tables once per process. `lint-imports` enforces
that the runtime core never imports a stack.
