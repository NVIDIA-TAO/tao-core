# CV catalog and configuration

`khai.core.cv.catalog` describes models for selection. `khai.core.cv.config`
defines how an operation is configured. Neither package imports GPU frameworks,
loads weights, downloads assets or implements model selection/execution.

The model configurations themselves live in the gear repositories: each repo that
carries them defines one `ConfigSpec` (`khai.core.cv.config.spec`) and publishes it
as a `khai.config` entry point. `specs()` returns the installed declarations; the
loader and the catalog reader discover every declared `models` package — one folder
per model — plus each declaration's sibling `common` package when it has one.
Tests install a declaration for a block through `installed()`, which resets every
dependent cache. The model-side layout (the `common/` building blocks and the
per-model packages) is documented in the gear repository's own docs — today
`tao-pytorch/docs/model-configuration.md`.

```text
src/khai.core/cv/
  catalog/
    __init__.py              # package docstring only; no imports or functions
    reader.py               # the one catalog reader: model manifests and task profiles
    tasks/                   # task profiles; no new task-selection implementation
  config/
    __init__.py              # small public config API (loader + declarations)
    spec.py                  # ConfigSpec, specs(), installed()
    models/
      __init__.py            # package docstring
      loader.py              # recipe/default/override resolution over declared packages
  workflows/
    __init__.py              # package marker only
    steps.py                 # step types, options and inputs/outputs
    definitions.py           # workflow loading and validation
    steps/                   # the step catalog, one <gear>.yaml per gear plus common.yaml
    <gear>/                  # predefined workflows, one folder per gear plus common/
      <workflow>.yaml
  defaults.py                # existing planner, runner and worker-service settings
```

## Catalog metadata

The packaged catalog holds task YAML in `tasks/<category>/` only; it exposes no
Python loading, lookup, caching or registry API of its own. Model entries live in
the declared models packages instead — each `<model>/catalog.yaml` of every
`khai.config` declaration. `catalog/reader.py` is the one reader, shared by the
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

`config/models/loader.py` applies the resolution rule over every `khai.config`
declaration: each declared `models` package contributes one folder per model,
discovered lazily on first use — the folder name (`_` → `-`) is the model id,
and the package must define `default_config.ExperimentConfig` (discovery fails
otherwise, and a model id declared by two packages fails naming both).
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
experiment defaults and do not belong in the gear repositories' `config/common/`.

## Compatibility and delivery

Model experiment bases live in `khai_pytorch.config.common.common_config`
(tao-pytorch); deployment defaults
use `cv.defaults`, and model configs use
`khai_pytorch.config.models.<model>`. The public `cv.config.load_model`, `model_schema`,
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
`khai_pytorch/config/models/siglip2/mining.py` (tao-pytorch) and inherited by PAS. It defaults to `null`.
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
