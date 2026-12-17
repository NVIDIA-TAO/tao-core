# khai.harness.cv

The host-side CV of KHAI: what the CV agent's loop calls to plan and run each teacher. It decides from numbers and metadata; every operation on data or a model is one Job that khai.op's `khai-op` runs in the GPU operation container. Contracts, vocabulary, predefined workflows and defaults are khai.core's (`khai.core.cv`). The CV agent, its loop and the khai.op actions are KHAI-243.

## Install and test

```bash
python -m pip install -e ".[test]"                    # from the khai/ folder; khai.core.cv installs with it
python -m pytest tests/harness/cv                     # the suites that run real Jobs skip
KHAI_TEST_CV_IMAGE=<ref>@sha256:<digest> python -m pytest tests/harness/cv   # every suite, Jobs through ComputeController
```

The harness never imports khai.op and never starts a process for a Job: every Job runs in a compute Project on a GPU worker, through ComputeController. `runner/operations.py` runs each Job on the gateway's injected compute (khai.integrations `RegisteredCompute`: the worker's ComputeController). The suites that run real Jobs (`tests/harness/compute_jobs.py`) start a worker on this machine and the gateway's compute backend in the test process, and run every Job through ComputeController in a compute Project of `KHAI_TEST_CV_IMAGE` (a pinned khai-cv operation image; Docker required); without it they skip. Only the GPU measure test needs a GPU.

## Use

The loop's ports, over one `CvContext` (the site's bindings; the registries and defaults default to khai.core's):

```python
from khai.harness.cv.context import CvContext
from khai.harness.cv.planner.input_determination import RequestInputDetermination
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.planner.model_selection import TeacherSelection

context = CvContext(bindings)
completion = RequestInputDetermination(context).complete(partial_request)  # .request, .applied
teacher = TeacherSelection(context).first_teacher(completion.request)
issues = TeacherSelection(context).teacher_issues(teacher, completion.request)
models = CvModelCatalog(context).summaries(completion.request["task"][0])
```

A gear session stages the request's data (`runner.staging`: `stage_datasets`, then `check_datasets` and `check_experiment`) and runs one plan revision (`runner.run_spec.run_revision`) with every Job going through ComputeController (`runner/operations.py`, on the session's `GearSite` over the gateway's injected `RegisteredCompute`: the containers of every image are opened when the session starts) (a Job that fails reports the controller's error and the last lines of its log, secret-looking values masked; a staging Job that crashed is reported as such, not as a layout problem). A deployment measurement taken on another device than the deployment's (`target.estimated`) does not become the run's `system` metrics, so the deployment guards stay unjudged (`runner.results.deployment_measurement`). The unit of work is Plan revision → Run → Job; the compute Projects a revision's Jobs run in are one container per revision (`execution_project_id`) and image, plus one for its sealed final benchmark.

A revision runs one of three gears — `data_gear`, `model_gear`, `hpo_gear` (each one's rules built in under `runner/gears/`) — and in-gear decision points (`check`, `route`) are answered by the run's answerer: the spec's `decisions.answerer` is the agent by default (a step's `ask` request parks on a `decision_requested` event and waits, the coded rule's verdict going only as its recommendation); `policy` answers with the rule directly, for tests and offline runs. The router is registered with the routing kind's request plus `ask` (`router_schemas`). An unanswered decision stops the run with `decision_unanswered` at its `decision_deadline` (`runner.engine.decision_timeout_s`); a gear session does not wait for an answer: a run that parks fails its session (the gear agent that answered was removed). Between gears the CV agent decides.

## Layout

```text
context.py      CvContext: the site's bindings, registries and defaults; no Job handle
registries/     task, model and workflow registries (from the khai.core catalog); catalog.py: the catalog view
planner/        before a teacher runs; no Jobs. One module per loop port:
                model_catalog.py  input_determination.py  model_selection.py
                and what they stand on: requests.py  feasibility.py  selection.py
task.py  gears.py  targets.py  defaults.py  extract.py
                the loop's TaskSpec, PlanSpec revisions and their gears, the targets judged, the
                site's task defaults, the stage outcome
loop/           the CV service (the khai.op actions), its store and session
recipes.py  execution/  the scripted gear recipes and backends
data_gear.py    the Data Gear session: stages the data and runs the revision on runner/
model_gear.py   the Model Gear session: runs the compress workflow on runner/
benchmark.py    the final benchmark session: scores the delivered checkpoint once on the sealed benchmark
gear_session.py what the gear sessions share (records, driver, decisions)
runner/         one gear session (one gear's run of one teacher); every Job through operations.py
                staging.py               the request's data staged and checked
                run_spec.py  check.py   a revision's run spec → step graph → run; the image check
                workflows/  steps/  decisions/  engine/    by role, then by gear
                gears/      every gear's step builders and coded decisions, built in:
                            common, data_gear, hpo_gear, model_gear (+ deploy.py)
                operations.py            the Job client
                selections.py            every iteration's mined samples joined for training
                mining.py                the site's mining method (neighbour selector or the model's hybrid mine)
                results.py  workspace.py  cache.py  compose.py
```

Tests are in `tests/cv` (shared fixtures in `tests/cv_support.py`).

## Loop ports

| CV agent loop port (KHAI-243) | Implemented by |
|---|---|
| `ModelCatalog` | `planner/model_catalog.py`: `CvModelCatalog` |
| `InputDetermination` | `planner/input_determination.py`: `RequestInputDetermination` |
| `ModelSelection` | `planner/model_selection.py`: `TeacherSelection` |
| `DataGear` | `data_gear.py`: `DataGearSessions` over `runner/staging.py` and `runner/run_spec.py` |
| `ModelGear` | `model_gear.py`: `ModelGearSessions` (the `compress` workflow; its `fit` and `measure_students` steps are not built yet) |
| Final benchmark | `benchmark.py`: `BenchmarkSessions` (`runner/run_spec.py` `benchmark_graph`, once per plan, in stage `final_benchmark`) |

The loop's TaskSpec is the core CV request (`khai.core.cv.schema.Request`): `task.py` completes it with the site's task defaults (`defaults.py`) and then `RequestInputDetermination`, and `gears.py` (`Teachers`) checks and compiles each revision's teacher through `TeacherSelection`.

## Rules

- The planner runs no Job, holds no Job handle and never imports the runner.
- The runner never imports the planner; every Job goes through `runner/operations.py`.
- The registries and `context.py` import neither.
- Nothing imports `khai.op`, numpy, torch, PIL, scipy or OpenCV.
- Every tunable value is read from the CV defaults (`khai.core.cv.defaults`), and every host default is read somewhere.
- Comparisons use `khai.core.cv.vocab` members, not string literals.

`tests/cv/test_cv_contracts.py` checks the imports, that every host default is read, and the comparisons on source.

## Extend

| To add | Change |
|---|---|
| A task (for example OD) | khai.core: its task profile, model manifests and workflow config. Nothing here. |
| A step type | khai.core's step catalog, a builder in `runner/gears/<gear>/steps.py`, and a rule in `runner/gears/<gear>/decisions/` if it decides. |
| A gear (for example HPO) | `runner/gears/<gear>/` (its `steps.py` and `decisions/`), a workflow config, and its gear session. |
| A loop port | One module in `planner/` if it decides before a teacher runs; in `runner/` if it runs Jobs. |
| Where Jobs run | The gateway's khai.integrations `RegisteredCompute` (the worker's ComputeController), injected by the composition root; `GearSite` (`gear_session.py`) checks the worker each time a session starts or resumes its plan Project (`preflight`: each image's registry login, the GPUs, the disk's free space; a failure fails the plan, resumed with `plan-resume`), then opens a container of each image (after checking how the worker gets the site's files: the folders it shares, else through S3 at `transfers_url`, the files each Job reads uploaded and delivered before it and its outputs downloaded after) and runs a site's Jobs in them, and the controller's `close_plan`/`cancel_plan` end a plan's compute Projects. |

## CI

Run the suites locally from `khai/` as shown in [Install and test](#install-and-test). The real-Job suites run only where `KHAI_TEST_CV_IMAGE` is set and Docker runs; otherwise they skip. Commit with `git commit -s` (the pre-commit DCO hook).
