# CV knowledge registry

`khai.core.cv.knowledge` holds the CV facts KHAI's agents and gears read: typed, sourced and dated, so a
number never comes without where it was measured and when a person last checked it.

## Files

| Path | What |
| --- | --- |
| `core/cv/knowledge/schema.py` | The registry document (`schema_version: 1`) |
| `core/cv/knowledge/registry/*.yaml` | The shipped entries (layer `core`) |
| `core/cv/knowledge/findings/*.md` | Reviewed experiment results, Markdown with front-matter (`verified_at`, conditions) |
| `core/cv/knowledge/questions.py`, `eval/khai.yaml`, `eval/tao.yaml` | The evaluation question sets (KHAI's generated collections; the TAO collections at tao-skill-bank 7.3.1) and their loader |
| `core/cv/knowledge/__init__.py` | `load_registry(site_dir)`, `Registry`, `FactKind`, `COLLECTIONS`, `KnowledgeDoc` |

## Entries

Every entry has `id` (unique; a site entry with a shipped id replaces it, never with another kind), `model`,
`source` (`kind`: repo, experiment, document, model_card or tao_skill_bank; `ref`; optional `url`,
`revision`), `verified_at` (ISO date, quoted in YAML) and `verified_by`.

| List | Fields |
| --- | --- |
| `deploy_support` | `runtime` (`trt` or `ort`, as `vocab.Runtime`), `precision`, `platform`, `supported`, `notes` |
| `benchmarks` | `preset`, `variant`, `dataset`, `split`, `metric`, `value`, `baseline {label, value}`, `hardware`, `latency_ms`, `conditions` |
| `alternatives` | `kind` (model, preset, variant), `target`, `when` |
| `hparam_findings` | `parameter` (config path), `range` (`low`/`high` or `choices`), `effect`, `conditions` |
| `licences` | `licence_id` (SPDX id or `LicenseRef-…`), `url`, `commercial_use` (yes, no, conditional), `derivatives`, `attribution`, `upstream` |
| `format_fields` | `data_format`, `field`, `type`, `required`, `description`: row fields a model uses beyond its task's `row_schema` |

A model has one licence: a site licence replaces the shipped one. Facts are read-only once loaded, and
`Registry.digest` identifies the exact content a decision used. The registry is not part of any binding's identity:
editing it changes no plan's fingerprint.

## Site layer

A site's `site.json` may name its layer and licence policy:

```json
{"knowledge": {"registry_dir": "knowledge", "licences": {"allowed": ["Apache-2.0", "MIT"], "require_known": true}}}
```

`registry_dir` is relative to the site file; every `*.yaml` there is a registry document. The site is refused
at load when the layer is invalid. These values are the CV defaults' `planner.knowledge` section.
