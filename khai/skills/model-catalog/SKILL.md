---
name: model-catalog
description: >-
  Read KHAI's model catalog: what a model pack lists (tasks, metrics, presets, variants, data format,
  licence), how to choose a teacher for a CV request, how to propose the next teacher when one falls
  short, and how a new model family is added as a pack. Load it before you pick or change a teacher,
  before you tell the user what KHAI can train, or when you add a model to the catalog.
---

# Model catalog

This tree documents the proposed skills layout. The gateway loads skills only from `khai/skills/`, so
nothing here reaches an agent yet. Today the procedure for a next teacher is the `next-teacher` skill
(`khai/skills/next-teacher/SKILL.md`); this page adds the context around it.

## What the catalog is

The catalog has three parts:

- **Task profiles**, one YAML file per task in `khai/core/cv/catalog/tasks/<category>/<name>.yaml`. A
  profile is the task contract: its id (`embedding.retrieval.v1`), its data format and row schema, its
  metrics, its scoring protocol, its failure kinds for gap analysis and its reference models.
- **Model packs**, one folder per model in `khai/core/cv/config/models/<pack>/`. The pack's
  `catalog.yaml` holds the selection facts; its Python sections, `experiment.yaml` and `presets/` hold
  how it runs. `khai/core/cv/catalog/reader.py` is the one reader of both.
- **Site bindings**, one per built-in model configuration. A binding is a teacher: the `catalog` action
  lists the bindings, and a plan names a binding id.

Only `siglip2-pas` is enabled (`BUILT_IN` in `khai/core/cv/config/spec.py`). The `siglip2` folder holds
the SigLIP2 sections that PAS extends; it has its own `catalog.yaml` but is not a model until
`BUILT_IN.enabled` names it.

## What the catalog lists for a model

| Item | Where it is | What to read in it |
| --- | --- | --- |
| Tasks | `catalog.yaml` `tasks` | Task profile ids the model serves, e.g. `embedding.retrieval.v1` |
| Metrics | the task profile's `metrics` | Each metric's id, direction, unit, aggregation and bounds |
| Presets | `presets/<name>.yaml` | A `description` and the `config` it sets; one has `default: true` |
| Variants | `catalog.yaml` `variants` | Released checkpoints `model.variant` may name |
| Data format | `catalog.yaml` `data_format` | Must equal the profile's `annotation.data_format`; rows follow its `row_schema` |
| Licence | `catalog.yaml` `license` | The licence id and the files to keep with delivered weights |

`catalog.yaml` also gives the operations the model supports (`train`, `evaluate`, `mine`, `export`,
...), its `requirements` (device, Python modules), `supports_epochs`, the model's own `methods` (gap
analysis, synthetic data), `shown_config` (the settings a proposal shows the user), `runtime_config`
(settings that never change what is learned or measured), `sources` (where weights and the starting
checkpoint come from), `parameter_count` (`null` means unknown) and `catalog` (published measurements;
`[]` means none were supplied).

Measured facts are kept apart from the pack, in the knowledge registry
(`khai/core/cv/knowledge/registry/<family>.yaml`): licences, deployment support, benchmarks,
alternatives, hyperparameter findings and data-format fields, each with its source and the date a
person verified it. The registry is in review (KHAI-524) and is **not built yet** in this branch: the
catalog rows here carry `performance_evidence: []`.

Never read a missing measurement as a low score, and never carry a public score over to the user's data.

## The tools

- `catalog` (optional `task_profile`): the rows of the site's bindings, model specs, task profiles and
  workflows. The binding rows come in the order they are tried as teachers: larger binding `priority`
  first, then the bindings without one, by id. A binding row gives `id`, `model`, `task_profiles`,
  `format`, `capabilities` (operations), `metrics` (only when it may evaluate), `workflows`,
  `requirements`, `options` and `priority`.
- `model` (`model_id`, a binding id): that row plus the binding's `config`, its `presets`, its
  `config_schema` and `supports_epochs`.

## Choose a teacher for a request

1. **Name the task.** Match the request to one task profile by what the model must output and how it
   is scored. If no profile fits, say that KHAI does not support the task yet. Do not stretch a profile
   to a task it does not score.
2. **List the candidates.** Call `catalog` with that `task_profile`. No binding row means no teacher.
3. **Check the data.** The dataset's rows must follow the profile's `row_schema` for the model's
   `data_format`. A model may need more fields than the schema requires (SigLIP2/PAS needs captions
   and attribute metadata: [its data format](multimodal/siglip2/configuration.md#data-format)).
4. **Check the KPI.** Its metric must be one of the profile's metrics, in that metric's direction and
   bounds.
5. **Check the licence and the requirements** against the user's use and the site (device, GPU count,
   budget).
6. **Pick the first row** unless the evidence says another fits better, and say why in one sentence.
7. **Pick a preset.** Without a reason, leave it out: the planner fills in the model's default preset.
   A request names one with `model.preset`; its own `model.config` applies over the preset.
8. **Pick a variant** only when the request needs it (higher resolution for small details, a smaller
   model for a tight deployment). The default is in the binding's `config`.

## When a teacher falls short

A teacher is done when its DEFT rounds stop without meeting the KPI, when its Model Gear stage does
not meet every target, or when a step fails on its model files. Then:

1. Read why it fell short: accuracy, fit to the deployment target, or a failed step.
2. If an untried teacher could fit, load `next-teacher` and follow it: take the first untried row from
   `catalog`, read it with `model`, draft the `gears`, check them with `revision_validate`, then
   `propose` with a one-sentence reason ("accuracy not met, find new teacher").
3. If no untried teacher could fit, or the plan's GPU budget is used, `finish` with `exhausted`.
4. If the data or the worker caused the failure, every teacher would fail the same way: `finish` with
   `exhausted` and the error as the reason.

Within one family, the registry records alternatives to try next, with when each applies. For
SigLIP2/PAS: the `full_finetune` preset, and a 384 px variant for failures on small attributes
([tuning](multimodal/siglip2/tuning.md)). A proposal can change only what its `gears` allow:
`model.model_id`, `model.checkpoint`, `data_gear` (`iterations`, `epochs`, `config`) and `budget`.

## Add a new model family

KHAI adds a model as a pack folder. A pack that only describes a model is not a teacher: the worker must
also run it.

1. **Task profile.** Use an existing profile, or add `tasks/<category>/<name>.yaml`. The file's
   `category` must equal its folder, and its id must be new. Its scoring lives in the CV operation
   package, which is moving to the TAO repositories.
2. **Pack folder.** `khai/core/cv/config/models/<pack>/`, where `<pack>` is the model id with `-`
   replaced by `_` (`siglip2-pas` is `siglip2_pas/`). It holds:
   - `catalog.yaml`: the `ModelMetadata` entry (`contract_version: 1`), with only supported variants and
     verified facts;
   - `default_config.py`: an `ExperimentConfig` (required: discovery fails without it), usually built
     from section modules (`model.py`, `train.py`, `dataset.py`, `deploy.py`) and the shared sections of
     `config/common/`;
   - `experiment.yaml`: the recipe over the Python defaults;
   - `presets/<name>.yaml` (optional): every preset sets the same settings, and exactly one is the
     default.
3. **Tuning candidates.** Mark the fields a search may change with `Tunable(...)` (bounds, scale,
   choices, `default_search`). The HPO Gear builds its default space from these marks.
4. **Enable it.** Add the folder name to `BUILT_IN.enabled` in `khai/core/cv/config/spec.py`.
5. **Worker entry.** `entry` (`pack:<Class>`) names the class the worker loads. The implementation
   belongs in the CV operation package, not in `khai/`.
6. **Facts.** Add the licence, deployment support and any measurements to the knowledge registry when it
   is built, each with its source.
7. **Check.** Resolve it with `load_model("<id>")` and `model_schema("<id>")`, and run the core catalog
   and config tests (`tests/core/unit/test_cv_catalog.py`).

Resolution order: Python defaults, then `experiment.yaml`, then the preset, then the request's
`model.config`.

## Task folders

The proposed folders are by task area. KHAI's own task ids use the category names on the right.

| Folder | KHAI task profile | Pack | Status |
| --- | --- | --- | --- |
| [multimodal/siglip2](multimodal/siglip2/README.md) | `embedding.retrieval.v1` | `siglip2-pas` | built |
| [depth-estimation/foundation-stereo](depth-estimation/foundation-stereo/README.md) | `depth.stereo.v1` | none | placeholder |
| [pose-estimation/foundation-pose](pose-estimation/foundation-pose/README.md) | none | none | placeholder |

KHAI also has profiles with no pack and no folder here: `depth.metric.v1`, `depth.relative.v1`,
`detection.boxes.v1`, `detection.grounding.v1`, `segmentation.instance.v1`, `segmentation.panoptic.v1`,
`segmentation.referring.v1` and `segmentation.semantic.v1`. A request for one of them has no teacher yet.
