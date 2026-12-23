# CV catalog and configuration

`khai.core.cv.catalog` describes models for selection. `khai.core.cv.config`
defines how an operation is configured. Neither package imports GPU frameworks,
loads weights, downloads assets or implements model selection/execution.

The model configurations are the stack plug-ins': each plug-in's
`config_package` (tao-pytorch's `khai_pytorch.config.models` today) holds one
package per model — its `catalog.yaml`, typed defaults and `experiment.yaml`
recipe — and the plug-in's sibling `config/common/` building blocks. `specs()`
(`khai.core.cv.config.spec`) returns one `ConfigSpec` per active plug-in's
`config_package`, pushed by `khai.op.plugins` when the plug-ins load, plus any
test-installed one: khai reads no other repository's configuration, and an
installed gear repository's `khai.config` entry point is ignored. The loader and
the catalog reader discover the folders each declaration enables in its `models`
package (every folder when `enabled` is unset) plus each declaration's sibling
`common` package when it has one. Tests install a declaration for a block
through `installed()`, which resets every dependent cache.

Task profiles are declared the same way: a declaration's `tasks` names a package
of `<category>/<name>.yaml` task-contract documents (kind `khai/task-contract@1`;
the model stack's `khai_pytorch.config.tasks`). Core keeps the `TaskProfile`
schema and the `task_digest` identity, not the task documents.

```text
src/khai.core/cv/
  catalog/
    __init__.py              # package docstring only; no imports or functions
    reader.py               # the one catalog reader: model manifests and declared task profiles
  config/
    __init__.py              # small public config API (loader + declarations)
    spec.py                  # ConfigSpec, specs(), plugin_specs(), installed()
    models/
      __init__.py            # package docstring
      loader.py              # recipe/default/override resolution over declared packages
  workflows/
    __init__.py              # package marker only
    steps.py                 # step types, options and inputs/outputs
    definitions.py           # workflow loading and validation
    declarations.py          # the installed gear declarations (steps.yaml, components.yaml and workflows as data)
    validate.py              # the catalog rules a workflow config must pass
  defaults.py                # existing planner, runner and worker-service settings
```

## Model presets

A model may offer named presets: `presets/<name>.yaml` beside its `experiment.yaml` in its
`config_package` model folder, each a `description` and the `config` it sets over the model's base
configuration (its Python defaults with `experiment.yaml`). One preset is the model's default
(`default: true`): it is part of the model's defaults (`load_model`, `model_recipe`'s `defaults`),
and a plan whose request names no preset uses it. Every preset of a model sets the same settings,
so choosing one replaces every value another would set; the loader checks this once, with exactly
one default and the base with each preset a valid configuration. `model_recipe` adds the presets to
the manifest (`PackManifest.presets`), and the `model` action lists them for the CV agent.

Every plan takes the same path, whichever preset it uses. A request may name one with
`model.preset` (only with one model, like `model.config`); when it names none, the planner fills in
the model's default (`model.preset = <name> (default)` in `defaults_applied`). The first teacher's
configuration is that preset's settings with the request's `model.config` over them, so a setting
the user gives still wins, and the plan keeps it as the teacher's `config`. The proposal names the
preset (`model_preset`).

siglip2-pas has two presets, which set how it trains: `lora` (the default), AS's TAO SigLIP2 PAS LoRA
recipe (LoRA adapters with rank 64 and alpha 128 on the attention projections of the last 24 blocks
of both towers, TAO's LoRA learning rates and weight decay without warm-up, fp16 with gradient
clipping at 1.0, metadata-compatible pairs promoted to positives, batch 64 with 8 accumulation steps
for TAO's 512 samples per step on one GPU, 5 epochs and no image augmentation), and `full_finetune`,
TAO's SigLIP2 PAS full fine-tuning (batch 16, 10 epochs, image augmentation on). Adding a preset is
one file in `presets/` with the same settings.

## Catalog metadata

Model entries live in the declared models packages — each `<model>/catalog.yaml` of every
declaration's `models` package (and of a test-installed package). Task profiles live in the declared
`tasks` packages the same way — every `<category>/<name>.yaml` of each declaration's `tasks` package;
the profile's `category` must equal its folder, a task id two packages both define is a duplicate,
and one package named by two declarations is read once. `catalog/reader.py` is the one reader, shared
by the host registries and the op service: `model_metadata()` returns the checked `ModelMetadata`
entries by pack folder name and `model_manifests()` composes each entry with its model recipe into a
`PackManifest`; `task_profiles()` returns the declared profiles by id, `task_profile(category, name)`
one of them and `task_digest(profile)` a profile's sha256 identity — what a Job's staged
`task_contract` names and `khai.op.tasks.install` verifies. Every cache resets when
`config.spec.installed()` swaps the declarations.

A consumer locates the task files of a declared package with the standard library:

```python
from importlib.resources import files

root = files("<declared tasks package>")   # e.g. "khai_pytorch.config.tasks"
task_file = root.joinpath("embedding", "retrieval.yaml")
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

A gear's `gear/steps.yaml` (in its repository, carried in the describe document's
`capabilities.gears.<name>.steps`) defines its supported workflow steps (evaluate, mine,
train, etc.), its `gear/components.yaml` (`...<name>.components`) the components those steps'
`build` lists call, and its `gear/workflows/<id>.yaml` the predefined workflows; the host installs the
joined declarations each time it loads the site (`Offers.declarations`, `load_site`) and
`workflows/declarations.py` is the installed value (`builtin()` is empty: tao-khai declares no
step type). A site whose described images declare no gear installs none, so removing a gear's
image from the config removes its step types and workflows; while a configured image has no
describe document yet, the installed value stays as it is. `workflows/steps.py`
interprets the step entries. `workflows/definitions.py` loads the predefined workflows
and validates settings and step dependencies.

`<name>` is the gear's name for the gear's home repo (it has a `gear.yaml`). A repo that is only
an image of a gear (tao-deploy: no `gear.yaml`, no workflow, no decision) files its step types and
components under its stack's name with `gear: null`, and each of its step types names its gear
(`gear: model_gear`, or `gear: null`); `GearEntry` refuses an entry that does not.

A gear's name is text: it is the `name` of a `gear.yaml` an installed document declares, and
tao-khai lists none (`vocab.py` has no `Gear`). The same holds for a gear's stop causes. A
`stop_if` item's `cause` is either the engine's own (`vocab.StopCause`) or the gear's text;
`gear.yaml` `stops` maps each cause of the gear to the contract reason a run result reports for
it (`vocab.StopReason`), and `GearDeclaration` refuses an engine cause or an unknown reason
there. `runner.results.Stop` reads the reason from the installed declarations: a cause no gear
declares reports no reason, and a gear's stop declared `needs_review` ends the plan.

A `components.yaml` entry is `{operation, uses: {methods, values}, summary, request, result}`:
the operation whose Job does the work (`null`: a decision the gear answers in its image), what
that Job carries, and the JSON Schemas of the request and the result
(`declarations.check_components`, `load_components`). The file may hoist the object schemas its
entries share into a reserved top-level `$defs` (`name -> schema`, which may reference each
other); an entry's `request` / `result` then carries `{"$ref": "#/$defs/<name>"}` and
`load_components` returns every entry expanded, so readers see the same mapping either way
(`declarations.compact` writes the hoisted form). The engine registers each from the
installed declarations and checks every request and result against them. The operation is a base
one (`vocab.Operation`) or a name of the gear's own: it is valid when the describe document of
the image that declares the component offers it (`operations`). The host checks that where it
checks a workflow (`Offers.unoffered`): a workflow whose step calls a component its image does
not offer the operation of is not listed, and a request naming it is refused
`no_image_for_operation` with the step, the operation, the component and the image.

A gear's `gear.yaml` `metrics:` — or the `gear/metrics.yaml` file of a repo that is only an
image (tao-deploy) — declares the non-task metric definitions it reports (`khai.cv.metric-definition.v1`
documents; a task's own metrics live in its task contract). Describe publishes them under
`capabilities.gears.<name>.metrics` and joins them into `capabilities.metrics`; the host reads
the join through `Offers.metrics()` for KPI metric validation.

The names in a step declaration are the gear's; tao-khai checks shapes:

- Option types (`steps.TYPES`): `boolean`, `integer`, `number`, `text`, `texts`, `object`, `role`,
  `roles`, `slot` and the shared request type `deployment`. A closed set of values is `text` (or
  `slot`) with `choices`; a structure is `object` with an inline `schema` (JSON Schema, checked on
  every value and shown in the step catalog). `steps.ALIAS_TYPES` are the named types of one gear
  (`search_space`): deprecated, kept only while a describe
  fixture still uses them (`tests/harness/cv/test_cv_option_types.py` fails when one is unused).

Request-level method choices and their run-scoped persistence are described in
[`run-methods.md`](run-methods.md). DEFT workflow version 2 uses `methods.mining`, not
`selection_policy`; embedding-space identity remains workflow/artifact context.
- Slots: a slot exists when a step type `gives` it. `check_workflow` checks that every slot a step
  needs was given by an earlier step or by the run's inputs; `vocab.Slot` lists only the slots the
  engine itself fills (`checkpoint`, `start`, `evaluation`, `accepted`). Every slot's kind is a
  `<owner>/<name>@<major>` id (`kinds.Kind`, `kinds.SLOT_KINDS`): the core table names the engine's
  slots and every exchange slot (one gear's step gives, another's needs); a gear's private slots
  are its `steps.yaml` top-level `slots:` table. The installed declarations merge all tables —
  `slot_kind_conflict` when one slot gets two kinds, `slot_kind_missing` when a named slot has
  none — and the step catalog shows each needs/gives entry with its kind (`{slot, kind}`).
- `kind` is the gear's text, for display.

A workflow may name a `result`: a decision component (a `components.yaml` entry without an
`operation`, or a `gear.yaml` decision point's) the engine runs once, as one `decide` Job in the
workflow's home image, when the workflow's run has ended — whatever its terminal state. Its answer
gives the parts of the stage result that replace the engine's defaults (`metrics`, `checkpoint`,
`model_id`, `report`, `details`), or `no_result` when the run gives none.

A workflow may use step types of other repos (`deft_mining`: the data gear's steps and the model's
base steps). It is predefined only when every step type it uses is declared
(`definitions.incomplete_workflows` names the others). Request and workflow validation still
need these helpers; they are shared contract validation, not workflow execution.
They are kept outside the model/task metadata catalog.
The request/workflow schema methods import this validation when called to avoid
circular imports and keep configuration-only imports independent of workflow data.

## Configuration resolution

`config/loader.py` applies the resolution rule over every declaration (the
plug-ins' and any test-installed one): each declared `models` package contributes the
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

Objects merge by key; arrays, scalars and null replace previous values. A field the schema
declares as a union (`anyOf`/`oneOf`/`allOf`/`not`, e.g. an optional whole document such as
`model.lora`) is atomic: its value replaces the previous one whole rather than merging keys
of another member — the leaf rule `config_override_issues` checks overrides by. Recipes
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
experiment defaults and do not belong in a plug-in's `config/common/`.

## A gear's own defaults

A value only one gear reads is not in `cv/defaults.py`. The gear declares it in its
`gear.yaml`, under `defaults`: the `values` and the JSON Schema they fit (`schema`). They travel
in the describe document of the gear's image (`capabilities.gears.<name>.gear.defaults`), and
tao-khai reads them from the installed documents only: `Declarations.gear_defaults(gear,
overrides)` in `cv/workflows/declarations.py`. Its readers are a layout decision's
`state.defaults` (the gear's own code reads its values there) and the staging of a gear session,
which reads the dataset roles whose embeddings the workflow's gears compare (`embedding_roles`).

A stage is named after the one gear its workflow's steps belong to. A workflow of steps that are
no gear's (a training, an evaluation, one step) is named after itself: that name is no declared
gear, so the stage has no gear defaults (`gear_defaults` gives `{}`). Its budget is the whole GPU
budget of the plan's revision, unsplit, and no embedding role is read for it. tao-khai splits no
budget itself: a split is a default the gear's own code reads.

**Site overrides.** A site overrides a gear's default under one key of its CV defaults overrides
(the site file's `cv_defaults`): `gears.<gear name>.<key>`.

```json
{"cv_defaults": {"gears": {"<gear name>": {"budget_splits": {"<part>": 0.8, "<other part>": 0.2}}}}}
```

- An override replaces the value of `<key>` whole. tao-khai does not know what a gear's value
  means, so it merges nothing inside one: an overridden mapping or list is the site's alone.
- `cv/defaults.py` keeps the `gears` section as given. It is checked where the gears are known:
  `load_site` checks it once the site's images are described (`Declarations.check_gear_overrides`),
  and `gear_defaults` checks the gear's merged values each time they are read. This is the one
  place the declared values and the overrides are merged.
- Refused, as `invalid_config` when the site loads:
  - an override for a gear that no described image declares defaults for; the error names the
    gear and the gears that do;
  - a value the gear's `defaults.schema` refuses; the error names the gear, the key and the
    schema keyword that refused it (`gears.<gear name>: <key> does not fit the gear's
    defaults.schema (minimum)`);
  - the key `methods`, which the engine fills in `state.defaults`.
- The schema is all tao-khai checks. A rule a JSON Schema cannot say (the shares of a budget
  split sum to 1) is the gear's to check where it reads the value.

**The default method of a module.** A module is a name the described images declare: the base
class of its methods names it in the image that registers them, and the describe document lists
each method under `capabilities.methods` as `<module>.<method>`. tao-khai lists no module
(`vocab.py` holds only the three its own code names: `ANALYSIS_MODULE`, `MEASURE_MODULE`,
`LABELING_MODULE`). `cv/defaults.py` keeps the `methods` section, `{<module>: {default: <method>}}`:
the site's choice of method per module, with a site's params overrides under
`methods.<module>.<method>`.

- `cv/defaults.py` checks the shape only: every module of the section names its `default`
  method, and each overridden method gives its params as a mapping.
- `load_site` checks a site's `cv_defaults.methods` against the described images once every
  configured image is described: a module no image declares a method of is refused as
  `invalid_config`, naming the module and the modules that are described; a method's effective
  params are checked against its described schema.
- A component's `uses.methods` names modules the same way: a workflow whose step calls a
  component of a module no described image declares is not offered, and says which module
  (`Offers.unoffered`).
- A Job that needs a module's method when the request names none and the defaults name no
  default for the module fails `unknown_method`, naming `methods.<module>.default`.

**How the default is chosen.** `resolved.method_choice`/`default_method` pick the first level
that names a method: the request's `method`, the site's `methods.<module>.default` (or its
`gears.<gear name>.methods.<module>` override), the bound model manifest's own `methods`, a
described method whose `default_for` matches the bound model's facts (for every key the claim
names — `traits`, `tasks`, `data_format` — the model states at least one listed value; the
manifest's `traits` are plain-text facts it states about itself), the declaring gear's
`gear.yaml` `methods`, and a described method marked `module_default`. `method_levels` keeps
the site and gear levels apart so the `default_for` match sits between the manifest and the
gear; `methods_table` merges them for the sections that only read params. Two methods claiming
one module's default the same way — two `default_for` matches for the bound model, or two
`module_default` marks in the joined `capabilities.methods` (`Offers.methods()` refuses them
naming both images) — are `ambiguous_method_default`. The model levels apply wherever the
bound model is at hand — the completed TaskSpec's `methods` (`effective_methods` resolves
them against the binding the plan takes first), a next-stage's stage settings and a gear
session's run spec all resolve the same order — so the request, the plan and the run agree.

**Keys that moved.** These override keys of `cv/defaults.py` are refused, and the error names
the key to use. They are not mapped to the new key.

| Old override key | Use instead |
|---|---|
| `planner.deployment.budget_splits` | `gears.<gear name>.budget_splits` |
| `limits.student_id_chars` | `gears.<gear name>.student_id_chars` |
| `planner.datasets.embedding_roles` | `gears.<gear name>.embedding_roles` |

`cv/defaults.py` holds no budget split: every gear declares its own, and no code of tao-khai
reads one.

## Compatibility and delivery

Model experiment bases live in the model plug-in's `config/common/` (tao-pytorch's
`khai_pytorch.config.common.common_config`); deployment defaults use `cv.defaults`,
and model configs use the declared packages' `config/models/<model>`. The public `cv.config.load_model`, `model_schema`,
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

`cv/schema/mining.py` defines `HybridMiningParams` and
`UncertaintyPolicy` — the shared contracts the host's iteration decisions and
the `mining.hybrid_mining` method's declared params model both validate
against. The method's shipped params are its declared `defaults` (reported by
`khai-op describe` under `capabilities.methods`); `cv/defaults.py` keeps only
each module's `default` method and a site's `cv_defaults` overrides. Selecting
`hybrid_mining` is explicit; workers receive resolved params rather than reading
defaults during execution.

SigLIP2's optional `scoring.prompts` section is defined in the model plug-in's
`config/models/siglip2/scoring.py` and inherited by PAS. It defaults to `null`.
A stored configuration that still carries the section as `mining` loads as
`scoring`; carrying both is refused.
Prompt concepts, exclusive/independent semantics, uncertainty weights and named
views must be supplied for uncertainty exploration. No task ontology is assumed.
Ordinary model operations and retrieval-only hybrid mining need no prompt bank.

`cv/schema/mining.py` owns `SampleIdentity`, `Exclusions`, `PredictionEvidence`,
`Match`, `ImageSample`, `ImageMiningRequest`, `MiningResult` and `MiningScores`. The
last three have schema version 1 and are exported as `image-mining-request.v1`,
`mining-result.v1` and `mining-scores.v1`. `MiningScores` is the file the model
stack's `score` writes and the data stack's `select` reads: the scored pool samples
and the failure queries (identity and optional prediction evidence each), their
embedding space, the evidence identities and the exclusions; each sample set names
its float32 `.npy` embedding matrix by content digest (`khai.op.mining` reads and
writes the three files). The image request holds already staged worker paths, not
remote artifact access; the selecting component's request (its gear's own) and the
`Selection` envelope continue to own artifact references and publication. NumPy arrays, duplicate
screening, ranking, model inference and host orchestration remain outside core.

## Dataset staging and layout preparation

A workflow that reads locations needs images offering `probe`, `snapshot` and
`check_disjoint`. The catalog reports missing operations. The request check also considers
optional dataset roles supplied by the caller.

An image can declare a layout preparation in `gear/preparations.yaml`. Each entry maps its
operation name to a JSON Schema for the options passed to the service. The declaring plug-in
must offer the operation and register its handler. A layout uses that name in its `prepare`
list. The host checks the options, routes to the declaring image and stages referenced objects
through the same verified file path as other dataset services.
