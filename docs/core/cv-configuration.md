# CV catalog and configuration

`khai.core.cv.catalog` describes models for selection. `khai.core.cv.config`
defines how an operation is configured. Neither package imports GPU frameworks,
loads weights, downloads assets or implements model selection/execution.

The model configurations are khai's own, laid out like tao-pytorch's `config/`:
`config/models/` holds one package per model — `siglip2` and `siglip2_pas`, each with
its `catalog.yaml`, typed defaults and `experiment.yaml` recipe — and `config/common/`
their building blocks (`common_config.py` and the field types). `BUILT_IN`
(`khai.core.cv.config.spec`) declares them and enables only `siglip2_pas`
(`siglip2-pas`, `embedding.retrieval.v1`): `siglip2` holds the SigLIP2 sections PAS
extends and is not a model until `BUILT_IN.enabled` names it. `specs()` returns that
declaration, plus those of an operation image's stacks ([below](#the-models-of-an-operation-image))
and any test-installed one. A host reads no other repository's
configuration, and an installed gear repository's `khai.config` entry point is
ignored. The loader and the catalog reader discover the folders each declaration
enables in its `models` package (every folder when `enabled` is unset) plus each
declaration's sibling `common` package when it has one. Tests install a declaration
for a block through `installed()`, which resets every dependent cache. tao-pytorch
keeps its own `siglip2` configuration for its SigLIP2 pack, and its
`tests/config/test_cv_siglip2_config.py` keeps the two copies identical. Its other
model configurations (`tao-pytorch/docs/model-configuration.md`) are declared by its
stack, so its image has them.

```text
src/khai.core/cv/
  catalog/
    __init__.py              # package docstring only; no imports or functions
    reader.py               # the one catalog reader: model manifests and task profiles
    tasks/                   # task profiles; no new task-selection implementation
  config/
    __init__.py              # small public config API (loader + declarations)
    spec.py                  # ConfigSpec, specs(), installed(); BUILT_IN enables siglip2_pas
    common/                  # building blocks: common_config.py, choices, fields, peft, variants
    models/
      __init__.py            # package docstring
      loader.py              # recipe/default/override resolution over declared packages
      siglip2/               # SigLIP2 sections, catalog.yaml, experiment.yaml (not enabled)
      siglip2_pas/           # the built-in model: catalog.yaml, default_config.py, experiment.yaml,
                             # presets/ (how it trains: lora.yaml, the default, and full_finetune.yaml)
  workflows/
    __init__.py              # package marker only
    steps.py                 # step types, options and inputs/outputs
    definitions.py           # workflow loading and validation
    steps/                   # the step catalog, one <gear>.yaml per gear plus common.yaml
    <gear>/                  # predefined workflows, one folder per gear plus common/
      <workflow>.yaml
  defaults.py                # existing planner, runner and worker-service settings
```

## The models of an operation image

An operation image can have more models than khai knows. Its stack plug-in then names the package with their configurations
(`StackPlugin.config`, a `ConfigSpec` like `BUILT_IN`), and `khai.op` registers where the declarations of the active stacks come
from (`cv.config.spec.register_source`). From then on the loader and the catalog reader find these models too, in this process
only. A test may install the same declaration that a stack of its image brings.

A host never imports `khai.op`, and it reads nothing of the image's packages. It asks the image: `khai-op describe` gives the
whole `PackManifest` of each model (`capabilities.manifests` of `cv.container.Describe`), with its defaults and its configuration
schema. How a site uses that is in [add a model of your own](../harness/add-a-model.md).

## Settings that a search can try out

A search for better training settings (HPO) tries out only settings that the model marks for it. The mark is part of the field in
the configuration of the model (`cv.config.tuning.Tunable`), and it says between which values a search makes sense:

```python
from typing import Annotated

from khai.core.cv.config.tuning import Tunable

lr: Annotated[PositiveFloat, Tunable(1e-6, 1e-3, scale="log")] = 6e-5
scheduler: Annotated[Scheduler, Tunable()] = "cosine"                  # a closed set of values: every one of them
epochs: Annotated[Epochs, Tunable(1, 50, default_search=False)] = 10   # only when a request names it
```

The type and the bounds of the field still say which values are allowed, and the range of the mark must lie inside them. The mark
reaches the JSON schema of the model (`automl`), so an image hands it on with the rest. A model without any mark cannot be
searched, and a request for that is refused.

## Model presets

A model may offer named presets: `presets/<name>.yaml` beside its `experiment.yaml`, each a
`description` and the `config` it sets over the model's base configuration (its Python defaults
with `experiment.yaml`). One preset is the model's default (`default: true`): it is part of the
model's defaults (`load_model`, `model_recipe`'s `defaults`), and a plan whose request names no
preset uses it. Every preset of a model sets the same settings, so choosing one replaces every value
another would set; the loader checks this once, with exactly one default and the base with each
preset a valid configuration. `model_recipe` adds the presets to the manifest
(`PackManifest.presets`), and the `model` action lists them for the CV agent.

Every plan takes the same path, whichever preset it uses. A request may name one with
`model.preset` (only with one model, like `model.config`); when it names none, the planner fills in
the model's default (`model.preset = <name> (default)` in `defaults_applied`). The first teacher's
configuration is that preset's settings with the request's `model.config` over them, so a setting
the user gives still wins, and the plan keeps it as the teacher's `data_gear.config`. The proposal
names the preset (`model_preset`).

siglip2-pas has two presets, which set how it trains: `lora` (the default), AS's TAO SigLIP2 PAS LoRA
recipe (LoRA adapters with rank 64 and alpha 128 on the attention projections of the last 24 blocks
of both towers, TAO's LoRA learning rates and weight decay without warm-up, fp16 with gradient
clipping at 1.0, metadata-compatible pairs promoted to positives, batch 64 with 8 accumulation steps
for TAO's 512 samples per step on one GPU, 5 epochs and no image augmentation), and `full_finetune`,
TAO's SigLIP2 PAS full fine-tuning (batch 16, 10 epochs, image augmentation on). Adding a preset is one file in `presets/` with the same settings.

## Catalog metadata

The packaged catalog holds task YAML in `tasks/<category>/` only; it exposes no
Python loading, lookup, caching or registry API of its own. Model entries live in
the declared models packages instead — each `<model>/catalog.yaml` of the built-in
`config/models/` (and of a test-installed package). `catalog/reader.py` is the one reader, shared by the
host registries and the op service: `model_metadata()` returns the checked
`ModelMetadata` entries by pack folder name and `model_manifests()` composes each
entry with its model recipe into a `PackManifest`; `task_profiles()` and
`task_profile(category, name)` read the packaged task YAML. Both caches reset
when `config.spec.installed()` swaps the declarations.

Consumers can locate the packaged task files with the standard library:

```python
from importlib.resources import files

root = files("khai.core.cv.catalog")
task_file = root.joinpath("tasks", "embedding", "retrieval.yaml")
```

A consumer parses task files as YAML and validates with
`khai.core.cv.schema.tasks.TaskProfile.parse(raw)`; model entries validate with
`khai.core.cv.schema.packs.ModelMetadata.check(raw)`. Validation schemas remain
shared in core; there are no host/worker registry classes here.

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
  selection on top of `catalog.reader`.
- **the op service (`khai.op.loader`):** read metadata needed by standalone
  operations through `catalog.reader`; `model_manifests` composes metadata with
  `cv.config.model_recipe`, validates `PackManifest` and returns independent
  copies. These are worker APIs; the host must not import the op service to load
  its catalog.

This change separates runtime recipes from model metadata and adds the optional
parameter-count field. Model descriptions follow the current configuration;
task profiles, model-selection policies and NAS behavior are unchanged.

## Workflow definitions

`workflows/steps/<gear>.yaml` defines the supported workflow steps (evaluate, mine,
train, etc.) of one gear, `steps/common.yaml` the steps every gear's workflow may use;
entries give options, dataset roles and input/output slots. `workflows/steps.py`
interprets these definitions. `workflows/definitions.py` loads predefined workflows
(one folder per gear, `common/` for the shared ones) and validates settings and step
dependencies. Request and workflow validation still
need these helpers; they are shared contract validation, not workflow execution.
They are kept outside the model/task metadata catalog.
The request/workflow schema methods import this validation when called to avoid
circular imports and keep configuration-only imports independent of workflow data.

## Configuration resolution

`config/models/loader.py` applies the resolution rule over every declaration (the
built-in one, those of an image's stacks and any test-installed one): each declared `models` package contributes the
folders its declaration enables, one per model, discovered lazily on first use — the
folder name (`_` → `-`) is the model id, and the package must define
`default_config.ExperimentConfig` (discovery fails otherwise, a model id declared by two
packages fails naming both, and an enabled folder the package lacks fails naming it).
Caller-supplied ids are only looked up, never imported. It replaces the former
`registry.py`; it does not perform model selection or execute model code.

The rule is explicit:

1. Per-model Python defaults, including the shared `common` sections.
2. The model folder's `experiment.yaml` recipe.
3. Caller-provided overrides.

Objects merge by key; arrays, scalars and null replace previous values. Recipes
and resolved configurations are validated before use — the generated JSON Schema
and then `ExperimentConfig.check`, so typed model validators also apply to
resolved recipes and overrides. Results are independent JSON dictionaries;
mutating one does not affect another call. Packaged recipes are cached on first
use, so restart a process after editing installed files.

`config_dirs()` returns the folders the configuration is read from: every
declared models package plus each declaration's sibling `common` package when it
has one, so worker source identity covers both common and model files. The
public API is `load_model`, `model_schema`, `model_recipe`, `config_dirs`,
`specs`, `ConfigSpec` and `installed` (`cv.config`); the declarations themselves
are `cv.config.spec`.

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

`cv/defaults.py` owns the existing planner, runner, container and worker-service
settings. Their values and public imports are preserved; they are not model
experiment defaults and do not belong in `config/common/`. Its `limits` include the
largest budget a plan may be given: `max_gpu_hours` (GPU-hours, GPUs x hours; 10000) and
`max_wall_clock_s` (the maximum runtime; 2592000 s, 30 days). A site overrides them like any
other default; `check` refuses a `planner.budget` above them.

A request's `budget` (`schema.common.RequestBudget`) holds `gpu_hours` and `wall_clock_s`, each
positive. `max_model_operations`, which it once accepted although nothing counted model
operations, is refused with what bounds a plan instead; a plan or gear request an earlier
release stored with it still loads (`schema.common.Budget` ignores it). A request's `gpu_count` (1 to 64) is
how many GPUs of one worker its plan gets; with `gpu_devices` it must be their number. The gear
requests (`data-gear-request.v1`, `model-gear-request.v1`) carry it as an optional field.

A request's `gears` (optional) says what the plan may do besides its `workflow`, by the name of the gear. Core only checks this
form. What can be said about a gear is in the folder of its skill, so the planner checks it. A site can have
[gears of its own](../harness/add-a-gear.md). Those of KHAI have these settings, and each one is optional:

- `hpo` (`khai/skills/hpo-gear/gear.py`): the search for better training settings, with `trials` (at most `MAX_TRIALS`, 50), `method`, `seed`,
  `default_first`, `space` (a `HyperparameterSpace`), `gpus_per_trial` and `epochs`. `null` counts as not asked for.
  What a request leaves out comes from the defaults' `planner.gears.hpo` (`trials` 8, `method` `random`, `seed` 0,
  `default_first` true), which also has the limits of every search space: `grid_points` (3), how many values a grid takes
  from a range without a `step`, and `sample_attempts` (20), how many draws in a row may be nothing new.
- `model` (`khai/skills/model-gear/gear.py`): small copies of the best model, with `precisions` (each one of `QuantizedPrecision`, none twice).
  The defaults' `planner.gears.model.precisions` are `[fp16, int8]`. `null` stays in the request, because it says something:
  KHAI adds this gear by itself for a limit on the latency or the memory, and `null` turns that off.

A defaults file without `planner.gears`, or without a part of it, loads with the same values. See [the plans](../harness/cv-workflow-plans.md#more-than-the-data-gear-the-block-gears).

`pipeline-request.v1` (`schema.request.PipelineRequest`) is a request of another kind: for a [pipeline that a site has
added](../harness/cv-workflow-plans.md#pipelines-of-the-site). It has the name of the `pipeline`, the user's answers
(`values`, in the groups of its questions), and the same `budget`, `gpu_type`, `gpu_devices` and `gpu_count`. Only it has `place`: the worker or the GPU type
of single steps, by step card. Core only checks
this form. Which answers are right is in the skills of the pipeline, so the planner checks them.

## Compatibility and delivery

Model experiment bases live in `cv.config.common.common_config`; deployment defaults
use `cv.defaults`, and model configs use `cv.config.models.<model>`. The public `cv.config.load_model`, `model_schema`,
`model_recipe`, `config_dirs` and `specs` APIs, and the compatibility `cv.defaults` API,
remain available. SigLIP2/PAS experiment
configs use schema version 2; their earlier compact worker configuration is being
migrated alongside the model implementation.

The Python loading API changes:

- Core no longer exports `MODELS_DIR`, `TASKS_DIR`, `model_metadata`, `task_profiles`
  or `task_profile` from `cv.catalog`, or `model_manifests` from `cv.config`.
- Worker callers use `khai.op.loader`; the checked-out op-service callers are updated.
- Host callers must implement their own resource loading and registry construction,
  validating data with core's schemas. Full manifests combine metadata with
  `cv.config.model_recipe(model_id)` and validate with `PackManifest.check`.
- Step helpers live in `cv.workflows.steps`; workflow helpers live in
  `cv.workflows.definitions`, as established in the earlier cleanup.

The inspected local harness reference `origin/dev/khai-244-harness-cv` still imports
loaders from `khai.core.cv.catalog`. It needs adaptation before it can use this core
revision. The current harness checkout is unchanged; harness compatibility is not
claimed. Its future loaders should check unique IDs and file/category placement,
keep optional model frameworks out of imports, and apply filtering/selection there.

Publish core and adapt host/worker consumers before updating their release pins.
Use matching core versions in host and worker. Rollback restores the core pin and
consumer changes together; there is no persisted-data migration.

## Mining configuration and records

`cv/schema/methods/mining.py` defines `HybridMiningParams` and
`UncertaintyPolicy`; `cv/defaults.py` holds complete composition-root hybrid
params. `knn_embedding` remains the default mining method. Selecting
`hybrid_mining` is explicit; workers receive resolved params rather than reading
defaults during execution.

SigLIP2's optional `mining.prompts` section is defined in
`config/models/siglip2/mining.py` and inherited by PAS. It defaults to `null`.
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
