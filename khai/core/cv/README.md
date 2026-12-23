# khai.core.cv

Image-owned versioned file schemas travel under
`capabilities.gears.<declaration>.schemas` (`gear/schemas.yaml`). Core's schema exporter can
include them with repeatable `--describe FILE` options, without importing an image's package.
See `khai/docs/core/schema-publication.md`.

Task profiles here contain shared annotation, metrics and scoring definitions only. Analyzer
settings live beside each data-image analyzer; `capabilities.task_analyzers` supplies the host's
failure vocabulary and default analyzer options. Reference-model prose lives in
`khai/docs/core/task-reference-models.md`. See `khai/docs/core/task-profiles-and-analyzers.md`.

Shared CV contracts, vocabulary and data that both the host (khai.harness) and the GPU worker (khai.op)
read, defined once so neither imports the other. CV planning, the DEFT loop and scientific policies are
implemented in khai.harness; GPU operations in khai.op; neither lives here. The package overview is the `khai.core.cv` docstring
(`__init__.py`); this file records the decisions behind it.

## Contents

| Module | Responsibility |
| --- | --- |
| `schema/` | every CV document as a pydantic model (request, experiment definition, workflow, plan revision / run spec, step graph, run events, reports, decisions, pack and job formats, components, experience-memory records and recall queries, gear sessions); `SCHEMAS` names the published ones |
| `vocab.py` | every closed set of CV names as enums (roles, branches, run / execution states, stop reasons, events, operations, ...) |
| `kpi.py` | the metric and KPI convention (objectives, guards, met / better) |
| `catalog/` | task profiles as YAML plus `reader.py`, the one catalog reader (model manifests from the declared packages, task profiles); [layout and APIs](../../../docs/cv-configuration.md) |
| `config/` | `spec.py` the declarations (every model configuration lives in a stack plug-in's `config_package`; no gear repository's `khai.config` entry point is read) and `models/` the loader's package (recipe/default/override resolution over the enabled folders of every declared package) |
| `workflows/` | the installed gear declarations (`declarations.py`: each described image's `gear.yaml`, `steps.yaml`, `components.yaml` and workflows, with the build grammar and the layout contract), the step catalog and the predefined workflows read from them (`steps.py`, `definitions.py`) and their shared validation (`validate.py`); no workflow and no step type is shipped here |
| `defaults.py` | shared deployment defaults for host and worker callers (limits, planner and runner values, the default method per module, a site's overrides of a gear's own defaults) |
| `payloads.py` | the `payload_type` of every CV document a generic khai.core record carries |
| `container.py`, `validation.py` | the operation container contract (Job layout, exit codes, image labels, the Job execution port); canonical JSON, digests, schema export |
| `planning.py`, `runs.py` | the planning envelopes (TaskSpec, CatalogQuery, Candidate, ...) and the runner's workspace layout |
| `resolved.py` | the decision values a Job carries (methods, embedding space, pool, datasets, scoring), resolved once from the defaults; the host builds Jobs with them and the worker reads only them |

## Decisions

- **Catalog data.** `catalog/` holds the task YAML and `reader.py`; the model entries live in
  the stack plug-ins' declared `config` packages (`config/models/<model>/catalog.yaml`, read for
  the enabled ones). Schemas stay in `schema/`. `reader.py` is the one reader, shared by host and worker. Workflow definitions
  and validation remain in `workflows/`.

- **Layering.** pydantic and pyyaml are used only inside `khai.core.cv`; generic khai.core modules never import
  them or `khai.core.cv`. `khai.core.cv` imports only generic names that exist on khai.core main (today:
  `errors.ValidationError`, `validation.validate_json` / `validate_schema`). Both rules are tests (`tests/unit/test_cv_layering.py`). CV-owned
  vocabulary replaces generic status enums: `vocab.Branch` is a run's outcome (what is still unmet: `task_unmet`, `system_unmet`, or `stop`; never a gear) and
  `vocab.RunState` the runner's run status; a host maps them onto its own
  records by value.
- **Documents.** The base `Document` (`document.py`) is strict, frozen and rejects unknown fields;
  `Model.check(value)` validates plain JSON and returns it unchanged (digests stay stable), `Model.parse` returns
  the typed object, `Model.model_json_schema()` is the JSON Schema. `cv/__init__` loads nothing;
  `SCHEMAS`/`export_schemas` are in `cv.schema`. No generated JSON Schema is committed
  (`python -m khai.core.cv schemas --out DIR`).
- **Placement.** Every CV contract, name and value is here, once: the ones the host and the GPU worker share,
  and the ones only khai.harness parts exchange (the planning envelopes, the runner's workspace layout, the
  catalog query, the gear sessions between the fine-tune loop and the gear agents). khai.harness keeps
  the logic and builds its tools' JSON Schema from these models (`validation.json_schema`); agent tools and
  agent I/O are the harness's (`khai.op` command and its skills); GPU operation code is khai.op's.
- **Workflows.** A workflow is one loop (gate, baseline, round x rounds, final), no stages. A gate stop ends
  the run; a baseline / round stop ends the rounds and the final steps still run.
  The workflow a stage of a gear runs is the stage's own, else the gear's `gear.yaml` `workflow`
  (the defaults name none); a gear's budget split is one of its own defaults (`gear.yaml`). What a workflow's steps do is its
  gear's: the declarations and the decisions of the gear's image.
- **Payload types.** Every CV `payload_type` is a constant in `payloads.py`; a type with a published schema is
  `khai.cv.<SCHEMAS key>`. The CV run result carries the checker's last branch as a typed `outcome`
  (`vocab.Branch`); a succeeded run, and only one, has it. Its `verdict` is that checker's last
  verdict whole (the unmet objectives and guards), when a checker ran.
- **Strict JSON data.** Shipped data and documents are strict JSON (they are digested and validated as
  JSON): an unbounded value is `null`, never `.inf`.
- **Packaging.** The YAML data ships as package data (`cv/**/*.yaml`, `tests/unit/test_cv_packaging.py`).

## What belongs to a gear

No workflow, step type, component or decision rule of a gear is in this package. A gear's
repository holds its `gear/` folder (`gear.yaml`, `steps.yaml`, `components.yaml`, `workflows/`)
and the rules its image runs; its describe document carries the declarations, and
`workflows/declarations.py` reads the installed documents. The host and the worker agree on a
gear only through those documents and the contracts here.

The default method of a module is declared in its gear's `gear.yaml` `methods` mapping.
tao-khai ships no method choices. A site may override a choice at
`cv_defaults.gears.<gear>.methods.<module>` or, during the transition,
`cv_defaults.methods.<module>.default`. Giving different choices under both keys is an error
that names both keys. Method parameter overrides remain under
`cv_defaults.methods.<module>.<method>`. `resolved.methods_table` joins the installed
declarations with those overrides; Jobs and layout decisions consume that effective table.

What this package holds that a gear reads (each row has a reader in tao-khai or in a second gear repository):

| Here | What a gear reads of it |
|---|---|
| `schema/components.py` | the engine's component interface and decisions; shared prediction-to-analysis request (`AnalysisRequest` and nested types), selection-to-training result (`Selection`), open request (`GearRequest`), measure result (`DeploymentCheck`) and export (`Exported`); every image declares its own components and bound operations |
| `schema/decisions.py`, `schema/mining.py`, `schema/methods.py`, `schema/export.py` | the decision documents, the selection policy and mining documents, the method envelope (`MethodSpec`, `MethodInfo`), the export metadata |
| `schema/gears.py` | `GearRequest`, `GearResult`: the one session request and result of every gear |
| `vocab.py` | shared file and engine names; precision and calibration names keep the export schema unchanged; `SearchMethod` is still read by the engine's `search_space` setting type; root-cause names live with their owning gear |
| `defaults.py` | `methods.<module>.default`, the site's choice of method per module (a module and each method's params contract are declared by the gear and reported under `capabilities.methods`; a site's override is checked against the described modules); a gear's own defaults are its `gear.yaml`'s, overridden by a site under `gears.<gear name>.<key>` |
| `kpi.py` | the system guards (latency, memory) a deployment is judged by |
