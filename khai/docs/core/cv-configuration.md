# CV catalog and configuration

`khai.core.cv.catalog` describes models for selection. `khai.core.cv.config`
defines how an operation is configured. Neither package imports GPU frameworks,
loads weights, downloads assets or implements model selection/execution.

```text
khai/core/cv/
  catalog/
    __init__.py              # package docstring only; no imports or functions
    models/<model>.yaml       # selection metadata and worker registration
    tasks/                   # existing task profiles; no new task-selection implementation
  config/
    __init__.py              # small public config API
    common/
      __init__.py            # package docstring
      common_config.py       # inheritable model experiment sections
      fields.py              # shared Annotated field aliases carrying descriptions
      choices.py             # shared (str|int, Enum) value sets
      variants.py            # ModelVariant and VariantRegistry
      architecture.py        # shared transformer-architecture fields/sections
      peft.py                # shared per-tower LoRA/full/frozen building blocks
    models/
      __init__.py            # package docstring
      loader.py              # recipe/default/override resolution and validation
      <model>/
        __init__.py          # package docstring
        model.py             # architecture and weight loading
        dataset.py           # data sources, loaders, augmentation
        train.py             # optimization, losses, PEFT, regularization
        deploy.py            # export and TensorRT
        mining.py            # optional model-specific acquisition config (SigLIP2)
        default_config.py    # evaluate/inference and ExperimentConfig
        experiment.yaml      # specific recipe overrides
    tasks/
      __init__.py            # placeholder; no task defaults yet
  workflows/
    __init__.py              # package marker only
    steps.py                 # step types, options and inputs/outputs
    definitions.py           # workflow loading and validation
    data/steps.yaml          # shared step definitions
    <workflow>.yaml          # predefined workflows
  defaults.py                # existing planner, runner and worker-service settings
```

All six current models use this layout: `dinov3`, `mask_grounding_dino`,
`oneformer`, `segformer`, `siglip2` and `siglip2_pas`. Public IDs retain hyphens
where applicable (`mask-grounding-dino`, `siglip2-pas`). The empty generic
`khai/core/config` scaffold and the old `cv/defaults.yaml` are removed.
Existing CV contracts, workflows and task scoring profiles remain available.
Every model folder contains `default_config.py`, `experiment.yaml`, a package
marker and the typed sections above. Model-specific sections are added only where
needed; PAS inherits the SigLIP2 prompt configuration. Typed sections and `ExperimentConfig` define both defaults and
validation; schemas are generated rather than maintained as separate dictionaries.

## Catalog metadata

The catalog is packaged data only: model YAML in `models/`, task YAML in
`tasks/<category>/`. It exposes no Python loading, lookup, caching or registry API.
Consumers can locate the files with the standard library:

```python
from importlib.resources import files

root = files("khai.core.cv.catalog")
model_file = root.joinpath("models", "siglip2_pas.yaml")
task_file = root.joinpath("tasks", "embedding", "retrieval.yaml")
```

A consumer parses model files as YAML and validates with
`khai.core.cv.schema.packs.ModelMetadata.check(raw)`. Task files use
`khai.core.cv.schema.tasks.TaskProfile.parse(raw)`. Validation schemas remain shared
in core; there are no host/worker registry classes here.

The `ModelMetadata` schema (`model-metadata.v1`) describes identity, description,
family, supported tasks and operations, worker entry/requirements, variants,
parameter count, optional tunable ranges (`params`) and published measurements
(`catalog`). It rejects runtime `defaults` and `config_schema` fields.

Only record supported variants and verified facts. `parameter_count: null` means
unknown; `catalog: []` means no verified public measurements are supplied. A
measurement should identify its dataset, metric/unit, variant, protocol and source.
Do not treat absent measurements as zero performance or infer customer-data accuracy
from public scores. This migration adds no benchmark claims or selection algorithm.

The consumer responsibilities are:

- **khai.core:** publish metadata and typed schemas; resolve model configuration
  through `cv.config.load_model`, `model_schema` and `model_recipe`.
- **khai.harness:** own host-side loading, discovery, registration, filtering and
  selection. Updating its CV registry loaders is follow-up work; this change does
  not modify harness.
- **khai.cv:** read metadata needed by standalone operations in `khai.cv.loader`.
  Its `model_metadata`, `task_profiles` and `task_profile` read fresh validated data;
  `model_manifests` composes metadata with `cv.config.model_recipe`, validates
  `PackManifest`, caches it and returns independent copies. These are worker APIs;
  the host must not import khai.cv to load its catalog.

This change separates runtime recipes from model metadata and adds the optional
parameter-count field. Model descriptions follow the current configuration;
task profiles, model-selection policies and NAS behavior are unchanged.

## Workflow definitions

`workflows/data/steps.yaml` defines the supported workflow steps (evaluate, mine,
train, etc.), their options, dataset roles and input/output slots. `workflows/steps.py`
interprets these definitions. `workflows/definitions.py` loads predefined workflows
and validates settings and step dependencies. Request and workflow validation still
need these helpers; they are shared contract validation, not workflow execution.
They are kept outside the model/task metadata catalog.
The request/workflow schema methods import this validation when called to avoid
circular imports and keep configuration-only imports independent of workflow data.

## Configuration resolution

`common/common_config.py` defines inheritable model experiment sections, following
TAO's common configuration layout. It uses KHAI's existing Pydantic `Document`
base rather than adding TAO field helpers, OmegaConf, Hydra, or GPU dependencies.
The classes are passive configuration: declaring an export or training setting
does not implement that operation in a worker.

| Base class | Shared settings |
| --- | --- |
| `CommonExperimentConfig` | model name, encryption key, results directory, optional W&B tracking (`wandb`: off by default; `mode` `offline` by default or `online`; no credential field) |
| `TrainConfig` | GPUs/nodes, seed, cuDNN, epochs, validation and checkpoint intervals, step-metric logging interval (`log_every_n_steps`) |
| `CheckpointerConfig` | optional top-K checkpoint selection and output naming |
| `EvaluateConfig`, `InferenceConfig` | devices, input checkpoint/engine, batch size, output directory |
| `ExportConfig` | checkpoint/ONNX paths, input dimensions, batch size and export format |
| `CalibrationConfig` | calibration inputs and sampling |
| `TrtConfig`, `GenTrtEngineConfig` | TensorRT workspace/profile and engine-build inputs |

Paths default to `None` and accept YAML `null`, including checkpoint and export
paths that TAO marks as mandatory with `???`. Required assets must be checked by
the operation before execution. Common defaults follow TAO (for example, 10
training epochs and seed 1234); tracking uses KHAI names and is disabled by default.
A batch size of `-1` means model/engine-selected or dynamic; zero is invalid.
Models override dimensions and add dataset, optimizer, loss and other specific
settings. Common classes do not import or reference model subclasses.

For example, a model's `default_config.py` can define:

```python
from pydantic import Field

from khai.core.cv.config.common.common_config import CommonExperimentConfig, TrainConfig
from khai.core.cv.schema.common import Positive, PositiveFloat


class ModelTrainConfig(TrainConfig):
    """Specialize shared training defaults for this model."""

    num_epochs: Positive = 20
    learning_rate: PositiveFloat = 0.0001


class ExperimentConfig(CommonExperimentConfig):
    """Compose this model's supported experiment sections."""

    model_name: str = "example"
    train: ModelTrainConfig = Field(default_factory=ModelTrainConfig)


config = ExperimentConfig.parse({"train": {"num_epochs": 5}, "results_dir": None})
values = config.model_dump(mode="json")  # includes inherited defaults
schema = ExperimentConfig.model_json_schema()
```

`Document.to_json()` excludes unset fields; use `model_dump(mode="json")` when
exporting effective defaults. Each instance has independent nested defaults.
Unknown fields, invalid types, invalid options and out-of-range values fail
validation. Model-specific execution checks remain in khai.cv.

The ten common classes cover the 68 field declarations in TAO's common config;
W&B's ten fields are also represented, plus KHAI's `mode` (offline unless set to
`online`; an online run reads `WANDB_API_KEY` from the worker environment, put
there by the credential provider). This is field coverage, not full TAO
configuration-framework compatibility. TAO additionally carries descriptions,
UI hints and AutoML metadata through custom dataclass field helpers and schema
conversion. KHAI keeps types, defaults, constraints and short descriptions in
Pydantic fields. Selected hyperparameters also expose `automl_enabled` as a Boolean
JSON Schema annotation. The plain YAML loader does not implement Hydra composition or
OmegaConf interpolation and required-value semantics. Null paths need an
operation-specific readiness check. Relationships such as GPU-count consistency
or TensorRT profile ordering also need explicit validation. `Document` freezes
field reassignment; repeated settings now use immutable tuple defaults, while the
remaining list and dictionary fields can still be mutated in place.

Every field carries a short `Field(..., description="...")` — a unit test asserts
no schema property ships undocumented. Closed value sets are `(str, Enum)`
(`vocab.Name`) or `(int, Enum)` classes: shared sets live in
`cv.config.common.choices`, model-specific sets at the top of each
`default_config.py`; single-value pins stay `Literal`. Field metadata stays next
to the default and constraints, using ordinary Pydantic `Field` arguments and
the shared `Tunable` annotation from `cv.config.common.fields`:

```python
# common/fields.py defines neutral aliases once:
Epochs = Annotated[Positive, Field(description="Number of training epochs, subject to the job budget.")]

# a model opts a field in at its own declaration:
class SigLIP2TrainConfig(TrainConfig):
    num_epochs: Tunable[Epochs] = 10
```

Only an explicit `automl_enabled: true` marks a tuning candidate; absent or false
means it is not a candidate. `Tunable` carries the marker inside the annotation,
so a field redeclared as `Tunable[Alias]` keeps both the alias's constraint and
its description. Tuning is a per-model decision: shared aliases and sections in
`config/common` never apply `Tunable`, and a model that inherits a neutral field
must redeclare it to opt in. The metadata appears
in `model_schema(model_id)`, including referenced definitions under `$defs`, and
never becomes a runtime configuration key or YAML value.

Current candidates include training epochs and learning rates in the DINOv3,
SegFormer, OneFormer and SigLIP2/PAS experiment sections, DINOv3 contrastive temperature/block count, segmentation optimizer
multipliers, and SigLIP2/PAS optimizer learning rates,
weight decay, warmup steps, scheduler choice, and trainable LoRA rank, alpha,
dropout and block count. Hardware, paths, checkpoint-reading adapter parameters
and undefined PA-loss settings are unmarked. LoRA fields apply only when PEFT and
the relevant tower mode are enabled; checkpoint-reading rank/alpha must remain
consistent with the saved checkpoint. An annotation does not implement AutoML,
define a search distribution or establish GPU support. A future harness consumer
must choose bounded search ranges, account for active settings and enforce job
budgets and architecture constraints. Existing validation bounds describe legal
values, not a recommended search range.

`cv/defaults.py` owns the existing planner, runner, container and worker-service
settings. Their values and public imports are preserved; they are not model
experiment defaults and do not belong in `config/common/`.

What goes in `config/common`: a field or section moves to common when two or
more declarations share its name, type and meaning. Shared fields use
description-carrying `Annotated` aliases (`fields.py`, `architecture.py`,
`peft.py`) so overrides keep the shared description; shared closed value sets
live in `choices.py`; single-value pins stay `Literal`. Keys, defaults or
meanings that differ per model stay in the model's `default_config.py`.

All six model families now use typed configuration classes. SigLIP2/PAS inherit
`CommonExperimentConfig` and the full operation sections. The existing image
workers inherit `RuntimeConfig` (device, seed and scoring options), with
`FineTuneConfig` and `ImageNormalizationConfig` shared where applicable. These
bases remain in the single `common/common_config.py` file. The old dictionary
helpers and per-model `model.py`, `dataset.py`, `train.py` and `evaluate.py`
configuration modules are removed.

The image workers retain their existing field names: `train.epochs`, `train.lr`,
`train.accumulation`, SegFormer's `img_size` and grounding's string-valued
`train_env.KHAI_DEFT_*`. Matching the typed format does not rename their execution
interfaces or advertise SigLIP2-only distributed/export/tracking features.
Mask Grounding DINO now explicitly declares constructor defaults that previously
lived only in its worker; `model.text_encoder_type` is a null asset placeholder.
OneFormer's tokenizer path also remains null until staged.

The full TAO-style `models/siglip2/experiment.yaml` now loads against the inherited
SigLIP2 schema. Undefined PA-loss settings and unset paths are `null`. Model-specific
runtime integration is still being validated; successful configuration loading
alone does not establish training/export compatibility or GPU coverage.

`models/loader.py` is needed to apply Python defaults → YAML recipe → caller
overrides and validate the result. It replaces the former `registry.py`; it does
not perform model selection or execute model code. Any sub-package of
`config/models/` is discovered lazily on first use: the folder name (`_` → `-`)
is the model id, and the package must define `default_config.ExperimentConfig`
(discovery fails otherwise). Caller-supplied ids are only looked up, never
imported. Validation runs the generated JSON Schema and then `ExperimentConfig.check`,
so typed model validators also apply to resolved recipes and overrides. The root
`evaluation.py` and model files that only forwarded shared settings are removed. Model-specific
sections are classes in each model's role modules. `tasks/` remains a placeholder
for future task-specific defaults.

Every model package mirrors TAO's per-model
`model.py`/`dataset.py`/`train.py`/`deploy.py`/`default_config.py` split: a class
lives in the module for the role it configures — architecture and weight loading
in `model.py`, data sources, loaders and augmentation in `dataset.py`, optimization,
losses, PEFT and regularization in `train.py`, export and TensorRT in `deploy.py`,
and evaluate/inference sections with `ExperimentConfig` in `default_config.py`. A
role with no classes keeps only a module docstring saying so. Classes defined in
a model package carry the model's prefix (for example `SigLIP2DataLoaderConfig`),
as TAO does, so schema `$defs` names are unambiguous across models;
`ExperimentConfig` keeps its name for the loader. Each model's
`default_config.py` defines `ExperimentConfig` for the complete document. The loader resolves Python defaults with
`ExperimentConfig().model_dump(mode="json")` and validates against
`ExperimentConfig.model_json_schema()`; `Document` serializes by alias, so grounding
preserves its worker's environment aliases. Default values and field constraints therefore
have one definition, without adding TAO, Hydra or GPU dependencies.

The other models' numerical recipes and worker keys are preserved. Nested
architecture, augmentation and optimizer settings now reject unknown fields,
invalid types and invalid ranges before execution; for example, SegFormer Adam
betas must be less than one. Task/gap options and grounding loss weights remain
explicit extensible mappings. Cross-field architecture relationships and asset
readiness still require worker validation.

Precedence is explicit:

1. Per-model Python defaults, including shared sections.
2. The model folder's `experiment.yaml` recipe.
3. Caller-provided overrides.

Objects merge by key; arrays, scalars and null replace previous values. Recipes
and resolved configurations are validated before use. Results are independent
JSON dictionaries; mutating one does not affect another call. Packaged recipes
are cached on first use, so restart a process after editing installed files.

```python
from khai.core.cv.config import load_model, model_schema
from khai.core.cv.defaults import load

common = load({"planner": {"selection": {"k": 5}}})
config = load_model("siglip2-pas", {
    "model": {"snapshot": "/khai/data/siglip2-snapshot"},
    "train": {"num_epochs": 2, "loss_type": "siglip"},
})
schema = model_schema("siglip2-pas")
```

The YAML file contains ordinary overrides, for example:

```yaml
model:
  variant: siglip2-base-patch16-224
train:
  num_epochs: 2
  loss_type: siglip
```

Common deployment/planning defaults retain their existing validation and budget
split replacement semantics. `khai.core.cv.defaults` contains their implementation
and remains the public import path.

## Adding or changing a model

Add its metadata YAML, typed `default_config.py` (defining `ExperimentConfig`)
and `experiment.yaml` recipe as a new sub-package of `config/models/`; the
loader discovers it without registration. Keep metadata variants consistent
with supported configuration choices. `cv.config.common.variants` provides the
shared `ModelVariant` document (a released checkpoint's fixed facts, such as its
native `image_size`, `is_dynamic` for dynamic-resolution releases) and
`VariantRegistry`, a lookup that also acts as a Pydantic
field constraint: `Annotated[str, registry]` accepts only registered ids and
emits them as the schema enum (see `SigLIP2VariantId`). Add tests for invalid
overrides and worker behavior. Do not add fields that the worker silently
ignores.

khai.cv continues to own losses, LoRA merging, checkpoint formats, device readiness
and tensor/asset checks. Configuration files are included in the worker binding's
source digest. No NAS search/execution behavior is introduced by this restructuring.

## Compatibility and delivery

The common-folder cleanup preserves the deployment defaults and DINOv3 training
settings. SigLIP2/PAS are separately migrating from compact worker configs to
experiment schema version 2; their earlier config keys are not compatible with
the new schema. Model IDs remain unchanged. `PackManifest` gains an optional
parameter-count field from the earlier metadata split; older manifests remain valid.

The Python loading API changes:

- Core no longer exports `MODELS_DIR`, `TASKS_DIR`, `model_metadata`, `task_profiles`
  or `task_profile` from `cv.catalog`, or `model_manifests` from `cv.config`.
- Worker callers use `khai.cv.loader`; the khai.cv callers are updated.
- Host callers must implement their own resource loading and registry construction,
  validating data with core's schemas. Full manifests combine metadata with
  `cv.config.model_recipe(model_id)` and validate with `PackManifest.check`.
- Step helpers live in `cv.workflows.steps`; workflow helpers live in
  `cv.workflows.definitions`, as established in the earlier cleanup.

The inspected local harness reference `origin/dev/khai-244-harness-cv` still imports
loaders from `khai.core.cv.catalog`. It needs adaptation before it can use this core
revision. The current harness package is unchanged; harness compatibility is not
claimed. Its future loaders should check unique IDs and file/category placement,
keep optional model frameworks out of imports, and apply filtering/selection there.

Core and its host/worker consumers change together in this source tree.
Use matching core versions in host and worker. Rollback restores the core and
consumer changes together; there is no persisted-data migration.

Model experiment bases live in `cv.config.common.common_config`; deployment defaults
use `cv.defaults`, and model configs use
`cv.config.models.<model>`. The public `cv.config.load_model`, `model_schema`,
`model_recipe` and `CONFIG_DIR` APIs, and the compatibility `cv.defaults` API,
remain available. `CONFIG_DIR` still points to the whole configuration tree, so
worker source identity includes both common and model files. SigLIP2/PAS experiment
configs use schema version 2; their earlier compact worker configuration is being
migrated alongside the model implementation.

## Mining configuration and records

`cv/schema/methods/mining.py` defines `HybridMiningParams` and
`UncertaintyPolicy`; `cv/defaults.py` holds complete composition-root hybrid
params. `knn_embedding` remains the default mining method. Selecting
`hybrid_mining` is explicit; workers receive resolved params rather than reading
defaults during execution.

SigLIP2's optional `mining.prompts` section is defined in
`cv/config/models/siglip2/mining.py` and inherited by PAS. It defaults to `null`.
Prompt concepts, exclusive/independent semantics, uncertainty weights and named
views must be supplied for uncertainty exploration. No task ontology is assumed.
Ordinary model operations and retrieval-only hybrid mining need no prompt bank.

`cv/schema/mining.py` owns `SampleIdentity`, `Exclusions`, `PredictionEvidence`,
`Match`, `ImageSample`, `ImageMiningRequest` and `MiningResult`. The last two have
schema version 1 and are exported as `image-mining-request.v1` and
`mining-result.v1`. The image request holds already staged worker paths, not
remote artifact access; existing `SelectRequest` and `Selection` envelopes
continue to own artifact references and publication. NumPy arrays, duplicate
screening, ranking, model inference and host orchestration remain outside core.
