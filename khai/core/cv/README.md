# khai.core.cv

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
| `catalog/` | task profiles as YAML plus `reader.py`, the one catalog reader (model manifests from the declared packages, task profiles); [layout and APIs](../../../docs/core/cv-configuration.md) |
| `config/` | `spec.py` the declarations (`BUILT_IN`: khai's own models; no gear repository's `khai.config` entry point is read), `models/` one package per model, as in tao-pytorch (`siglip2_pas`, the one `BUILT_IN` enables, and `siglip2`, the sections it extends) and `loader.py` recipe/default/override resolution over the enabled folders, `common/` their building blocks |
| `workflows/` | predefined workflows under one folder per gear (`common/` shared), the step catalog (`steps/<gear>.yaml`) and their shared validation |
| `defaults.py` | shared deployment defaults for host and worker callers (`planner.workflows`, per-gear budget splits, limits) |
| `payloads.py` | the `payload_type` of every CV document a generic khai.core record carries |
| `container.py`, `validation.py` | the operation container contract (Job layout, exit codes, image labels, the Job execution port); canonical JSON, digests, schema export |
| `planning.py`, `runs.py` | the planning envelopes (TaskSpec, CatalogQuery, Candidate, ...) and the runner's workspace layout |
| `resolved.py` | the decision values a Job carries (methods, embedding space, pool, datasets, scoring), resolved once from the defaults; the host builds Jobs with them and the worker reads only them |

## Decisions

- **Catalog data.** `catalog/` holds the task YAML and `reader.py`; the model entries live in
  `config/models/` (`catalog.yaml` per model folder, read for the enabled ones). Schemas stay in
  `schema/`. `reader.py` is the one reader, shared by host and worker. Workflow definitions
  and validation remain in `workflows/`.

- **Layering.** pydantic and pyyaml are used only inside `khai.core.cv`; generic khai.core modules never import
  them or `khai.core.cv`. `khai.core.cv` imports only generic names that exist on khai.core main (today:
  `errors.ValidationError`, `validation.validate_json` / `validate_schema`). Both rules are tests (`tests/unit/test_cv_layering.py`). CV-owned
  vocabulary replaces generic status enums: `vocab.Branch` is a run's outcome and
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
  `defaults.planner.workflows` names the workflow of each of the three gears (``hpo_gear`` is
  declared, its workflow still ``None``); budget splits are per gear that names a workflow.
  `quantize` stops the Model Gear at ONNX: no deployment, the fit ladder gates on accuracy only
  (largest drop `max_drop` against the baseline) and the kept rung is exported with `export.json`
  (`schema/export.py`, `khai.export.v1`); `compress` still fits against a deployment.
- **Payload types.** Every CV `payload_type` is a constant in `payloads.py`; a type with a published schema is
  `khai.cv.<SCHEMAS key>`. The CV run result carries the checker's last branch as a typed `outcome`
  (`vocab.Branch`); a succeeded run, and only one, has it.
- **Strict JSON data.** Shipped data and documents are strict JSON (they are digested and validated as
  JSON): an unbounded value is `null`, never `.inf`.
- **Packaging.** The YAML data ships as package data (`cv/**/*.yaml`, `tests/unit/test_cv_packaging.py`).

## Configurations by gear

| Gear | Configuration files |
|---|---|
| Data gear | `workflows/data_gear/deft.yaml`, `deft_mining.yaml`; `workflows/steps/data_gear.yaml`; `schema/gears.py` (`DataGearRequest`, `DataGearResult`); `schema/methods/` `gap_analysis.py`, `mining.py`, `augment.py`, `synthetic.py`, `auto_labeling.py`, `verify.py`; `schema/mining.py`; `schema/decisions.py` (failure modes, routing); `defaults.py`: `methods.<module>` of those six modules; the SigLIP2 prompt bank (`mining.prompts`) is defined in `config/models/siglip2/mining.py` |
| Model gear | `workflows/model_gear/compress.yaml`; `workflows/steps/model_gear.yaml`; `schema/gears.py` (`ModelGearRequest`, `ModelGearResult`); `schema/methods/` `nas.py`, `distill.py`, `quantize.py`, `compile.py`, `measure.py`; `schema/decisions.py` (next fit action, student precision, student shortfall, search space, students, Pareto pick); `kpi.py` (the system guards: latency, memory); `defaults.py`: `methods.<module>` of those five modules |
| All gears | `workflows/common/train.yaml`, `evaluate.yaml`; `workflows/steps/common.yaml`; `workflows/definitions.py`, `steps.py` (the loaders); `vocab.py`; `defaults.py`; `resolved.py`; `container.py`, `payloads.py`; `schema/`; `catalog/`; `config/`; `kpi.py`, `planning.py`, `runs.py`, `document.py`, `validation.py` |

How a gear is told apart: `vocab.Gear` names it; `vocab.MODULE_GEAR` maps a method module to its gear
and `vocab.OPERATION_MODULE` an operation to its module; a step type's gear is the file it is declared
in; a workflow's gear is its folder.

The HPO gear's configurations arrive with that gear.
