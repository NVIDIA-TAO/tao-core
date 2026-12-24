# Computer-vision plans on the workflow engine

The [plans on the workflow engine](workflow-plans.md) know nothing about models or data. This page is about the part that
does: `khai.harness.cv.plan` (`CvDomain`) and `khai.harness.cv.report` (the report and the delivery). The steps
themselves have [their own page](cv-workflow-steps.md).

Status: implemented for the Data Gear. Whole plans run in the tests, from the request to the delivery, with the real
worker program (`khai-op`) and a made-up model. No GPU Job has run through them yet, and no plan of a user uses them yet:
plans still run through the CV service (`harness/cv/loop/`).

| Where | What |
| --- | --- |
| `plan/domain.py` (`CvDomain`, `CvSite`) | The answers to all questions of the plan layer |
| `plan/request.py` (`Requests`) | From a request to the proposal, and from the proposal to the plan |
| `plan/changes.py` | A request with the user's change in it, and whether the user has to approve it again |
| `plan/spec.py` (`PlannedWork`) | What a request asks for: its steps, rounds, targets and limits |
| `plan/choices.py` | Which ready workflow file a gear starts from, and what to change in it |
| `plan/models.py` (`PlanModels`) | Which model each gear works on, and with which methods |
| `plan/prepare.py` (`Preparation`) | Gets what a gear needs: the start model, weights, data folders, the worker |
| `plan/values.py` (`approved_gear`) | What `${plan.…}` means in the file of a gear |
| `plan/results.py` | The best result of all gears, and how the plan stands with it |
| `plan/texts.py` | What the user hears about a round, a gear and the end |
| `report/delivery.py` (`PlanReports`) | The report while the plan runs, and the folder that the user gets |
| `report/rounds.py`, `report/steps.py` | What each round did, read from what the engine has saved |
| `report/record.py`, `report/root_causes.py` | `report.json` and `report.md`; the report on the root causes |

## From a request to a plan

KHAI completes the request with the site's defaults and checks it, as it always did (`cv/task.py`). Three things are new:

- **Work that KHAI cannot run is refused at once**, before anybody approves it: a step that no ready file has, a loop
  without one of its steps, a second training in one round, data that is not a folder of the gateway's machine.
- **The number of GPUs is fixed in the proposal.** Without a wish of the user it is the number of GPUs of the first
  connected worker (`gpu_count_basis: gpus_of_first_worker`). Every step that needs a GPU gets that many, and the GPU
  budget counts each of them.
- **The servers are fixed in the proposal**: each server that the plan calls, with its model and its address. When one of
  them changes before the approval, the plan has to be proposed again.

A limit that no step can measure, such as how fast the model is on its device, gives a warning (`guard_not_measured`). It
counts as not met until somebody has measured it.

## A change of a plan

The user has to approve the changed plan when it can cost more or does something new: more GPU-hours, time, rounds, models,
epochs or GPUs, a harder target, other data, another model, method, workflow or server. Everything that has no rule counts
as new. Only a plan that gets smaller goes on at once: fewer rounds, a smaller budget, an easier target.

## What a gear needs

KHAI gets this after the approval, once for each model, and keeps it with the plan (`Plan.prepared`):

- the start model, in KHAI's own file store. A file of the user must still be the one that was approved;
- the weights that the model is built from, and the person detector when the plan makes synthetic images;
- which of the data sets marked `if_present` are there. That is decided once for a plan;
- the worker, when the user has named single GPUs.

A source that does not answer is a problem outside KHAI, so the plan waits and tries again. A missing folder or a changed
file ends the plan as `failed`, and the user can resume it.

## Which gear runs next

The first gear is `data`, with the approved model. While the target is missed and the plan may try another model, the next
one is `data-2`, then `data-3`, each with the next model of the catalog that can do the work. The plan supervisor decides
whether it is worth it.

| The request | Ready file of the skill `deft` |
| --- | --- |
| mines and trains (the DEFT loop) | `workflow.yaml` |
| trains on the user's own training set | `workflows/train-only.yaml` |
| only mines | `workflows/mining-only.yaml` |
| only looks where the model fails | `workflows/gap-only.yaml` |
| only scores the model | `workflows/score-only.yaml` |

The status of the plan says which file to start from (`start_from`), which steps to leave out (`leave_out`) and what else
to change, in one sentence each (`change`). `tests/harness/cv_gateway_support.py` follows exactly these words, so they
are enough to write a right file.

## How a plan ends

| Status | When |
| --- | --- |
| `candidate_found` | The best model meets every target |
| `exhausted` | It does not, and nothing more may run |
| `completed` | The work is done, and nobody judges it: it only scores, looks for failures, mines or trains |
| `stopped` | The user stopped it, or a changed plan took its place |
| `failed` | It cannot go on. The reason says what went wrong |

The numbers of the evaluations decide this, never an agent. The best model is the best one of all rounds and all gears,
not the last one. The test set is scored once, after that choice, and from GPU-hours of its own. It is not scored when the
user stops the plan, when the time is up, or when the plan makes no model.

## What the user gets

`<workspace>/<plan>/delivery/`, also for a plan that was stopped or has failed:

| File | What |
| --- | --- |
| `report.md`, `report.json` | The report. It is new after each round while the plan runs |
| `model_card.json` | The model, its targets, its score on the test set, and the names of the other files |
| `<model>.model` | The best model, when the plan trains one |
| `training/` | What the training of that model has logged |
| `gap_report.json`, `root_cause_ledger.json`, `root_cause_report_round_<nn>.md` | The last gap analysis |
| `mined_samples.jsonl`, `mined_selection.json` | The rows of a plan that mines and does not train |
| `request_trace.json` | The user's requests that the plan came from |

Each file is written beside its place and then moved, and a copy is compared with its checksum. So a file is there whole,
or not at all. A plan that has failed and goes on gets a new delivery at its end; files that no longer belong to it are
taken away.

## How it is tested

- `tests/harness/cv/test_cv_plans.py`: whole plans, each way to end, a second model, a restart, a plan that takes over.
- `test_cv_plan_request.py`, `test_cv_plan_changes.py`, `test_cv_plan_choices.py`, `test_cv_plan_models.py`,
  `test_cv_plan_prepare.py`, `test_cv_plan_results.py`, `test_cv_plan_texts.py`, `test_cv_report_rounds.py`: every rule
  on this page.
