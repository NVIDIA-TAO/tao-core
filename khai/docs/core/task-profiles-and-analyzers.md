# Task Profiles and Analyzers

The task profiles — declared data (`<category>/<task>.yaml` documents of kind
`khai/task-contract@1` in a declaration's `tasks` package, today the model stack's
`khai_pytorch.config.tasks`; `khai.core.cv.schema.tasks.TaskProfile` is the shared schema) —
define annotation formats, metric identities and bounds, scoring protocols and scoring options.
A Job may stage a further profile as its `task_contract`, which `khai.op.tasks.install` registers
by digest. Every model of a task is measured by the same scoring implementation, the model stack's
task scorers, which the model plug-in registers and `khai.op.tasks` resolves per task profile.

Analyzer configuration belongs to the data image. Each analyzer reads the adjacent
`khai_data_services/ops/tasks/<category>/<task>/gap_analysis.yaml`: its failure kinds,
thresholds, slice boundaries and analyzer version. These files are packaged with the data
distribution. The relocation does not change any of their values.

`khai-op describe` publishes the declaring image's analyzer metadata under
`capabilities.task_analyzers.<task-profile-id>`, with `failure_kinds` and `default_options`.
The host's task registry reads this metadata through `Offers`, without importing an analyzer.
Two images declaring the same task analyzer are refused. An image with no analyzer contributes
no vocabulary; neither the host nor a model-only worker falls back to analyzer settings in core.
Task scoring is the model image's and works without the data image; an image without the model
stack has no scorer, and `score`/`score_all`/`metrics` on a task fail `UnsupportedOperation` there.

Describe also publishes what the image knows of tasks under `capabilities.tasks` (`{id: sha256 +
contract}`, the task profiles its declared `tasks` package defines), `capabilities.metrics`
(`{id: sha256 + definition}` — every task contract's metrics plus the gear-declared metrics of
`gear.yaml` `metrics:` / `metrics.yaml`, `khai.cv.metric-definition.v1` documents; one id under
two different definitions fails describe), and `capabilities.scoring` (`{task_id: {scorer, bundle,
requires}}` — the `<module>:<qualname>` of each task's registered scorer, the sha256 of the
`khai.scorer-bundle.v1` document that ships it (the declaring stack's `scoring_package` as portable
source: its `.py` files, `{task_id: "<module>:<qualname>"}` entries, the runtime it needs) and that
`requires`). The bundle documents publish whole under `capabilities.scorer_bundles`
(`{sha256: document}`) and every image reports `capabilities.scorer_runtime`
(`{python, numpy, api}`). The host joins them through
`Offers.tasks()`, `Offers.metrics()` and `Offers.scorers()`: the same id under different
digests across images is `task_digest_conflict` / `metric_digest_conflict` and refuses
planning, naming both images. `packaged.task_profiles(offers)` serves the joined set while
describe documents exist, the declared `tasks` packages otherwise.

A KPI objective's metric must be a metric of its task or one a described image publishes
(`unknown_metric`); its direction and bounds come from that definition, and a stated direction
that contradicts it is refused. A target on a task's own metric needs a described image with
the task's scorer (`no_scorer`); a published deployment metric is measured, not scored.

When a Job names a task its target image does not publish with the same digest, the host
stages the contract document (canonical `khai/task-contract@1` JSON) into the Job's inputs and
adds `task_contract: {sha256, path}` to it; `khai.op.tasks.install` verifies the digest before
the task resolves. The plan's provenance records the contract sha256 beside the scoring
protocol. An image that publishes the task under a different digest never gets the Job —
planning refused it already.

The same carries for the scorer: an evaluation's provenance records the scorer bundle's sha256,
and two evaluations made by different bundles never compare — keep-best refuses
`scorer_digest_mismatch` (a value recorded before the scorer digest existed compares as it did).
The engine's `evaluate_predictions` step scores a predictions file on any image whose
`scorer_runtime` satisfies the bundle's `requires` (python major.minor equal, numpy spec, api
major equal — `compatible` in `schema/scorers.py`), so the task's own scoring runs where the
model stack is not installed; the Job stages the bundle read-only by digest like a code bundle.

`TaskProfile.parse` and `TaskProfile.check` adapt saved v1 profiles by discarding only the retired
`gap_analysis` and `reference_models` fields before strict JSON validation. Other unknown fields
and invalid metric types remain errors. Reference implementations are documentation only; see
[Task Reference Models](task-reference-models.md).

Adding a task intentionally still needs three coordinated changes: its shared profile in core,
its common scoring implementation in the model repository's scoring package, and its analyzer in
the data repository.
This is a task-definition boundary, not a closed list of gears.
