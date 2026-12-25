# Computer-vision steps of the workflow engine

The [workflow engine](workflow-engine.md) knows no computer vision. This page is about the part that does: the step
cards of the DEFT skills, what KHAI adds to them, and which data each step may read. How a request becomes a plan with
such files, and what the user gets, is on [the page of the plans](cv-workflow-plans.md).

Status: implemented for the Data Gear (score, gap analysis, mining, generation, training, keep the best model). The
files run from start to end in the tests with the real worker program (`khai-op`) and a made-up model. No GPU Job has
run through them yet. Plans use them on a site that has [chosen the workflow engine](cv-workflow-plans.md#how-a-site-chooses).

| Where | What |
| --- | --- |
| `khai/skills/deft-*/skill.yaml` | The step cards |
| `khai/skills/deft/workflow.yaml`, `khai/skills/deft/workflows/` | Ready workflow files, to be copied |
| `harness/cv/kit.py` (`CvKit`) | What KHAI adds to a file when it is compiled, and what it refuses |
| `harness/cv/roles.py` | Which data each step may read |
| `harness/cv/jobs.py` (`JobTask`) | `job:` on a card: writes `job.json`, reads the Job's answer |
| `harness/cv/deft/` | The fixed rules: routing, the rows of all rounds, the better model, the target |
| `harness/cv/formats.py`, `contracts.py` | What is inside the values that steps hand on; the request and the answer of each Job |
| `harness/cv/methods.py`, `mining.py` | The methods of a plan and the servers that they call |

## The step cards

| Card | What it does | It can stop the loop with |
| --- | --- | --- |
| `deft-data/snapshot` | Freezes the folder of one role | |
| `deft-data/check_disjoint` | Proves that no two data sets share an image | |
| `deft-evaluate` | Scores a model on the proxy set, under `final:` on the test set | |
| `deft-analyze` | Finds where the model fails | |
| `deft-route` | Sends each failure to mining or to generation (a fixed rule) | `no_failures`, `needs_review` |
| `deft-mine` | Picks rows of the mining pool that look like the failures | |
| `deft-generate` | Makes new images | |
| `deft-train/accumulate` | Adds the rows of this round to those of all rounds before (a fixed rule) | `no_data_left` |
| `deft-train/train` | Trains on these rows, always from the start model | |
| `deft-train/train_on_set` | Trains on a training set that the user has | |
| `deft-keep-best/check` | Does the start model reach the target already? (a fixed rule) | `target_met` |
| `deft-keep-best/keep` | Keeps the better model (a fixed rule) | `target_met`, `no_gain` |

## The ready files

| File | For a plan that | Steps to take out |
| --- | --- | --- |
| `workflow.yaml` | improves a model in rounds (the DEFT loop) | `generate` when the plan does not generate; `benchmark` and `final:` when it has no test set |
| `workflows/score-only.yaml` | only scores a model | |
| `workflows/gap-only.yaml` | only looks where a model fails | |
| `workflows/mining-only.yaml` | only picks rows for the user | `benchmark` when it has no test set |
| `workflows/train-only.yaml` | trains on a training set of the user | `benchmark` and `final:` when it has no test set |

## What KHAI adds when a file is compiled

A card cannot know the approved model, the method's settings or the site. `CvKit` adds them, so the compiled file says
everything that a Job will be asked:

- **The model** with all its settings, for each Job that runs it. The file has these settings once; the steps point to
  them. A training has the ones on top that the user has agreed to for it (`hyperparameters`), such as a smaller batch
  size. They are no part of the Job's request: there the training program takes only settings that a search may change
  (`tunable_fields`).
- **The method** of the plan with all its settings (`params_from` on the card), and every other value that the Job
  decides with. The worker images decide nothing themselves.
- **The servers.** A Job reaches only the servers that its method calls, and gets only their keys.
- **The test set** for the mining step, so no row that looks like a test image is picked.
- **What the router must know**: the kinds of failure of the model, and whether the file has a step that generates.
- **The last stage** (`final_benchmark`) for the scores under `final:`. Only these Jobs may open the test set.

It refuses a step that the model cannot do, another method than the approved one, a method whose server is missing, a
step that reads the failures of the other one, a file that trains but does not hand on its best model (`best`), a test
set score of another model, and rows that are picked but neither trained on nor handed on.

## Which data a step may read

These rules hold whatever a workflow file or an outside skill says (`roles.py`):

1. A folder of the plan enters through one `snapshot` step, which freezes it. So all steps read the same rows.
2. Each step reads the data of its own role. Nothing trains on the proxy set, and no model is scored on training rows.
   What a step makes of a data set keeps the role of that data set.
3. Before rows are picked or a model is trained, one `check_disjoint` step has compared all data sets of the file. A
   plan with a test set always has it in this check.
4. The test set goes to three places only: this check, the mining step (KHAI connects it) and the scores under
   `final:`. It is never handed on, also not through a value of the loop or a setting that names its folder.

## How a Job runs

`JobTask` is the `job:` part of a container step:

1. It fills in the request of the card and checks it against the contract of the Job (`contracts.py`). A wrong request
   never starts: the step fails with `bad_request` and the name of the wrong field.
2. It writes `job.json` for `khai-op run`, with every stored file that the Job reads under its SHA-256. The same try
   always gives the same key, so after a restart the worker finds the Job again.
3. The model uses the GPUs that were booked for the step, numbered from 0. A method calls only the servers that the plan
   was approved with, also when the site has others now. A step that names any other server is refused.
4. The answer is checked against the contract. Every file that the Job lists is checked and saved in the file store. A
   data set is saved with the places of its files there, not with the places that the program saw. So the same rows are
   the same data set in every plan, and a plan that takes the place of another one does not train again.
5. `job/` in the step's folder keeps `job.json`, `result.json` and `operation.log`.

When a Job fails, its own error is shown. `vlm_rate_limited` counts as `rate_limited`, so the card's `retry` can repeat
the step; exit codes 2 and 3 are `bad_request`; anything else is `program_error`.

## Formats

| Format | What it is | A file can read, for example |
| --- | --- | --- |
| `model-checkpoint` | A model file | |
| `khai.dataset.v1` | A frozen data set | `role` |
| `khai.root-cause-ledger` | What the gap analysis remembers of the rounds before | |
| `khai.evaluation` | The score of a model, with the model itself | `checkpoint`, `metrics`, `embeddings` |
| `khai.gap-analysis` | Where a model fails | `failures`, `provenance` |
| `khai.routing` | Which failures go where | `status` |
| `khai.selection` | Rows picked from the mining pool | `count`, `sample_ids` |
| `khai.generated-rows` | Rows that a generator made | `count`, `dataset` |
| `khai.training-rows` | All rows of all rounds | `selection`, `pool_used` |

The first three are stored files. KHAI keeps the others as JSON, and checks them too when a program of another skill
wrote them.

## How it is tested

- `tests/harness/worker_image.py`: `khai-op` with a made-up model. It checks each request as strictly as the real one.
- `tests/harness/cv/test_cv_workflow_files.py`: every ready file from start to end, each way in which the loop stops, a
  worker without shared folders, two GPUs, and Jobs that fail.
- `tests/harness/cv/test_cv_jobs_as_today.py`: the DEFT loop asks the workers for the same Jobs as the CV service does
  today, and decides the same. It goes away together with the old way.
- `test_cv_kit.py`, `test_cv_roles.py`, `test_cv_job_task.py`, `test_deft_steps.py`, `test_cv_formats.py`: every rule
  on this page.
