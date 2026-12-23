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

A gear session stages the request's data (`runner.staging`: `stage_datasets`, then `check_datasets` and `check_experiment`) and runs one plan revision (`runner.run_spec.run_revision`) with every Job going through ComputeController (`runner/operations.py`, on the session's `ExecutionSite` over the gateway's injected `RegisteredCompute`: the containers of every image are opened when the session starts) (a Job that fails reports the controller's error and the last lines of its log, secret-looking values masked; a staging Job that crashed is reported as such, not as a layout problem). A deployment measurement taken on another device than the deployment's (`target.estimated`) does not become the run's `system` metrics, so the deployment guards stay unjudged (`runner.results.deployment_measurement`). The unit of work is Plan revision → Run → Job; the compute Projects a revision's Jobs run in are one container per revision (`execution_project_id`) and image, plus one for its sealed final benchmark.

A revision runs one gear's workflow. No gear's rule is built in: every gear's rules run in its own image (`runner/decisions.py` sends each decision as a `decide` Job, `runner/steps/layout.py` asks the image for a step's build list while the graph is built, `gear_result.py` asks it for the workflow's `result`), and a run's decision points (the engine's KPI & Config checker and the ones a gear declares) are answered by the run's answerer: the spec's `decisions.answerer` is the agent by default (a step's `ask` request parks on a `decision_requested` event and waits, the coded rule's verdict going only as its recommendation); `policy` answers with the rule directly, for tests and offline runs. A gear's decision component is registered from its described schemas (`runner/decisions.py` `register_remote_decisions`). An unanswered decision stops the run with `decision_unanswered` at its `decision_deadline` (`runner.engine.decision_timeout_s`); `Runner.pending_decision` is what a gear session reports so the scheduler can wake the gear agent. Between gears the CV agent decides.

## Gear sessions

A stage has one step whose job is the session request (`khai.core.cv.schema.gears.GearRequest`: the gear by name, the workflow it runs, that workflow's settings, the model binding and its starting checkpoint, the datasets, the KPI, the deployment, the budget). `GearSessions` (`sessions/sessions.py`) is the backend (an `ExecutionPort`) of the stages of one name (the gear a stage's workflow's steps belong to, else the workflow's id), one instance per name.

- `submit` records the request and starts a driver thread (`sessions/driver.py`).
- The driver checks the worker (`ExecutionSite.preflight`, each time it starts or resumes; a failure fails the session with `worker_preflight_failed`, which fails the plan), opens the containers of the request's plan Project on the worker (`ExecutionSite.open`), prepares the model files, builds the revision's run spec (`sessions/build.py`: it stages the data the workflow reads, runs the experiment checks of `runner.staging` and stamps the run with the request's gear) and runs it (`runner.run_spec.run_revision`). A session the failed check ended resumes when its plan is resumed (`submit` again).
- `status` reads the session record (`sessions/records.py`); a session no driver of this process advances is resumed by a new one (the run is saved, so it continues where it stopped).
- `result` is the session's result (`khai.core.cv.schema.gears.GearResult`, built by `gear_result.session_result` once the run ended): what a gear reports beyond the header is its `details`.
- A driver error fails the session with its message (an unexpected one is also logged), so the stage never waits on a dead driver.
- `cancel` during staging cancels the staging Job that runs (`SessionCancel`); during the run, the run stops at its next safe point. An ended session releases its plan's execution resources (`ExecutionSite.release`).

Who answers a decision the run parks on is the request's `decisions.answerer`: `policy` (the scripted flow) never parks; `agent` parks, the session reports the decision (`pending_decision`) and resumes when it is answered (`answer_decision`, by the plan executor through an agent task).

The session's Jobs run on its `ExecutionSite` (`site/`) through ComputeController. The site names no gear: it runs Jobs on a worker.

| Module | What it holds |
|---|---|
| `site/site.py` | `ExecutionSite`: what a site is made of, its folders on the host and in a container, the containers of a plan Project (`open`, `release`), the configured images' offers (`offers`) |
| `site/sharing.py` | Which of the two `SiteFiles` classes a worker needs, decided once per worker instance: the mount check, else the S3 transfers check |
| `site/files.py` | `SiteFiles`, how a worker gets the site's files: one interface and its two classes, `MountedFiles` (the worker mounts the site's folders) and `TransferredFiles` (the files go through S3). They answer what differs: what a container mounts and where it sees a path, a Job's request and command, what moves before and after a Job |
| `site/transfers.py` | What `TransferredFiles` needs: object URLs, the bucket record (`objects.json`), the deliveries, the probe, the transfers-only Jobs |
| `site/preflight.py` | The worker's preflight check and its report |
| `site/describes.py` | The describe Jobs that fill the describe store, and the one place a site reads its offers: the documents the store lacks are fetched there, and the offers are kept for the site once none is lacking |
| `site/jobs.py` | `SiteJobs`: one Job's stage, submit, status and cancel |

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
loop/           the CV service (service/: the khai.op actions and the loop rules, see The CV
                service), its store and session
recipes.py  execution/  the stages' steps (the one gear-session step; the scripted recipe) and
                the scripted backends
sessions/       the one gear session of every gear, on a site (see "Gear sessions"):
                sessions.py  the backend the plan loop calls (GearSessions)
                driver.py    the thread that advances one session
                build.py     the run spec of a session's job
                records.py   the session record on disk
site/           the site that runs Jobs on a worker (see "Gear sessions"):
                site.py       ExecutionSite: its folders and containers
                files.py      SiteFiles: how the worker gets the files, on shared folders
                              (MountedFiles) or through S3 (TransferredFiles)
                sharing.py    which of the two a worker needs, decided once per worker instance
                transfers.py  what S3 needs: the bucket record, the deliveries, the probe
                preflight.py  the worker's preflight check
                describes.py  the describe Jobs that fill the describe store
                jobs.py       one Job's stage, submit, status and cancel (SiteJobs)
gear_result.py  a session's result: the header of every gear, the parts its workflow's `result`
                decision gives (else the run's own)
runner/         one gear session (one gear's run of one teacher); every Job through operations.py
                staging.py               the request's data staged and checked
                run_spec.py  check.py   a revision's run spec → step graph → run; the image check
                workflows/  engine/      by role
                steps/      plan.py (StepPlan and the runner binding), build.py (a declared build
                            list → Jobs), layout.py (a step laid out by its gear's decide Job),
                            checker.py (the KPI & Config checker), keep_best.py, parking.py
                decisions.py             a gear's decision as a decide Job in its image (RemoteDecision)
                operations.py            the Job client
                results.py  workspace.py  cache.py  compose.py
```

Tests are in `tests/cv` (shared fixtures in `tests/cv_support.py`).

## Loop ports

| CV agent loop port (KHAI-243) | Implemented by |
|---|---|
| `ModelCatalog` | `planner/model_catalog.py`: `CvModelCatalog` |
| `InputDetermination` | `planner/input_determination.py`: `RequestInputDetermination` |
| `ModelSelection` | `planner/model_selection.py`: `TeacherSelection` |
| `DataGear`, `ModelGear` | `sessions/sessions.py`: `GearSessions(site, gear)`, one instance per stage name (`loop/session.py` `StageSessions`), over `runner/staging.py` and `runner/run_spec.py` (a step type whose declaration has neither a `build` list nor a `layout` is not built: a workflow that uses it fails `not_implemented`) |

The loop's TaskSpec is the core CV request (`khai.core.cv.schema.Request`): `task.py` completes it with the site's task defaults (`defaults.py`) and then `RequestInputDetermination`, and `gears.py` (`Teachers`) checks and compiles each revision's teacher through `TeacherSelection`.

## The CV service

`loop/service/` is the KHAI CV service: every action the agents run, and the loop rules behind them.

The CV agent proposes a plan (`propose_plan`, kept per owner as the plan proposal); once the user approves it, Intake creates exactly that plan (`approve_plan`). A plan made by `create_plan`, `approve_plan` or `replan` waits `queued` until the plan executor starts it. The plan supervisor drives the loop; the service decides what is allowed. An attempt is a list of stages: the first is the gear and workflow of the plan's request, and each later one is a gear the plan supervisor chose. After each stage the plan supervisor judges the stage against its targets, then:

- every target met: finish with that stage as the candidate to deploy;
- something unmet (the stage's verdict: `task_unmet` or `system_unmet`) and an offered gear addresses it: start that gear as the attempt's next stage (`next-stage`), from the stage's checkpoint;
- otherwise: propose the next model (a new revision with its gears), or finish as exhausted.

The service names no gear: a stage's gear is text, the gears a plan can choose are the ones the site offers (`gears.offered_gears`: what each addresses, its default workflow, its guide), and what a stage runs is data it is given (`recipes.StageInputs`: its name, its workflow, its settings, the checkpoint of the stage before it). A stage's recipe goes by its place in its attempt (`StagePorts`), never by its gear's name; its name only picks the backend its jobs are filed under.

Write actions take a caller-chosen `idempotency_key`: repeating a call returns the first response, and reusing a key for different arguments is a conflict. Write actions only change stored state; `reconcile` is what submits, polls and cancels jobs.

Every decision of the plan supervisor (propose, next-stage, finish) writes a new revision of the plan: the previous PlanSpec with its revision increased, the decision recorded and, for propose, the next model's gears. The original plan (revision 1) and every revision are kept; attempts record what actually ran and the revision whose gears they ran.

A service acts for one owner (a user or chat session): it lists, reads and changes only that owner's plans, and idempotency keys are unique per owner. `reconcile` advances every owner's started plans, and `queue` lists every owner's plans for the plan scheduler.

The user's command about an existing plan is a plan command (`plan-command`: `change` or `stop`), posted by Intake and handled by the plan supervisor (`replan`, `stop`); while a plan has a pending command its `next` is `command`. The supervisor's report marks the command handled (`record-run` with its `command_id`), and the user is told.

The user is told (`queue`'s `to_report`, recorded by `reported`) when a plan starts (`submitted`), when each stage of a running plan ends, with its values and failed steps (`progress`), when a plan has waited for the plan supervisor's decision longer than `ServicePorts.decision_overdue_seconds` after a stage ended (`decision_overdue`, once per stage), when a plan command was handled (`handled`) and when the plan ends (`ended`).

When a stage's worker fails the gear session's preflight check (see *Where Jobs run* under [Extend](#extend)), the plan fails (`failed`) with the check's report as its reason, without a decision of the plan supervisor: its `ended` item carries that report as `raw_error`, which the user sees as it is. Once the user fixed the worker, `resume_plan` runs the same plan again from where it stopped. A plan input the gateway cannot read before the run (`site_input_unreadable`) or data the session cannot stage in the task's layout (`site_input_invalid`: a role's location cannot be staged, e.g. an image the annotations name is missing, or the disjoint check finds two roles sharing samples) fails the plan the same way — the step's error as its reason — and the resumed plan stages the fixed data again.

A gap analysis whose VLM endpoint still rate-limits it after its retries (a step failed with `vlm_rate_limited`) fails the plan the same way, with the step's error as its reason, but the plan resumes by itself: `queue` lists it under `resuming` with its `resume_at` (`ServicePorts.rate_limit_resume_seconds` after it failed), and the plan scheduler calls `resume_plan` with `automatic` once that time has come. At most `ServicePorts.max_auto_resumes` automatic resumes follow each other; after them the plan stays failed until the user resumes it (which starts the count again). Meanwhile the user can resume it at once, or stop it (`stop`: the automatic resume is cancelled and the plan is `stopped`).

The user can also retry a plan that ended — `failed` or `exhausted` — from where it stopped (`retry`, Intake's `plan-retry` action; the plan supervisor cannot issue it): the last stage's succeeded steps keep their recorded results and its failed and not-run steps run again, or, when the stage ended succeeded, the plan waits for the plan supervisor's decision under the retry's budget. An exhausted plan retries only with a raised budget (`retry {budget: {gpu_hours: <new plan total>}}` — `budget_exhausted` without one, `invalid_retry` when it is no raise; the attempt's revision is pointed at the retry's so its raised gears' budget applies). The retry is recorded as a revision (`{action: retry, decided_by: user}`).

One plan executor drives a started plan at a time: `start` and `status` with `lease` take or renew its lease (`LEASE_SECONDS`), and a plan leased to another executor is refused with `plan_leased`.

| Module of `loop/service/` | Holds |
|---|---|
| `service.py` | `CvService`: the actions; one that changes a plan delegates the work to one part below, and one that takes an idempotency key runs once per key |
| `schemas.py` | the constants and the JSON Schemas of the actions |
| `state.py` | `ServicePorts`, `WriteCall` and `ServiceState`: what the parts share, and the lookups several of them use |
| `plans.py` | `PlanWrites`: plans, plan proposals and plan revisions |
| `stages.py` | `StageLifecycle`: an attempt's stages from start to end (reconcile, the budgets, the judgment on a stage, stop, resume) |
| `next_stage.py` | `NextStage`: the next stage of an attempt, and what an ended stage left unmet |
| `delivery.py` | `Delivery`: the finish of a plan and its delivery folder |
| `reporting.py` | `Reporting`: the plan commands and what the user is told |
| `views.py` | `Views`: the status views |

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
| A step type | The gear repository's `gear/steps.yaml`: a `build` list, or `layout: <component>` with the decision in the gear's `gear/decisions/`. Nothing here. |
| A gear (for example HPO) | The gear repository: `gear/gear.yaml` (`addresses`, `state`, `workflow`, `defaults`, `result`, `guide`, its decision points), `gear/steps.yaml`, `gear/workflows/` and `gear/decisions/`, published through its image's describe document; here only its gear session. |
| A loop port | One module in `planner/` if it decides before a teacher runs; in `runner/` if it runs Jobs. |
| Where Jobs run | The gateway's khai.integrations `RegisteredCompute` (the worker's ComputeController), injected by the composition root; `ExecutionSite` (`site/site.py`) checks the worker each time a session starts or resumes its plan Project (`preflight`: each image's registry login, the GPUs, the disk's free space; a failure fails the plan, resumed with `plan-resume`), then opens a container of each image (after checking how the worker gets the site's files: the folders it shares, else through S3 at `transfers_url`, the files each Job reads uploaded and delivered before it and its outputs downloaded after) and runs a site's Jobs in them, and the controller's `close_plan`/`cancel_plan` end a plan's compute Projects. |

## CI

Run the suites locally from `khai/` as shown in [Install and test](#install-and-test). The real-Job suites run only where `KHAI_TEST_CV_IMAGE` is set and Docker runs; otherwise they skip. Commit with `git commit -s` (the pre-commit DCO hook).
