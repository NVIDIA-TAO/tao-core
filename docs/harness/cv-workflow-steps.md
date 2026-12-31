# Computer-vision steps of the workflow engine

The [workflow engine](workflow-engine.md) knows no computer vision. This page is about the part that does: the step
cards of the DEFT skills, what KHAI adds to them, and which data each step may read. How a request becomes a plan with
such files, and what the user gets, is on [the page of the plans](cv-workflow-plans.md).

Status: implemented for the Data Gear (score, gap analysis, mining, generation, training, keep the best model), for the
search for better training settings (HPO), and for small copies of a model (Model Gear: quantize, export, compile, measure).
The files run from start to end in the tests with the real worker program (`khai-op`) and a made-up model. Of the real GPU
programs, only those of the DEFT loop have run through them, with SegFormer and as plain processes ([more](add-a-model.md)).
No real language model has done the review of a round. How plans use the files is on
[the page of the plans](cv-workflow-plans.md).

| Where | What |
| --- | --- |
| `skill.yaml` in `khai/skills/data-gear/*/`, `hpo-gear/propose/` and `model-gear/*/` | The step cards |
| `workflow.yaml` and `workflows/` in `khai/skills/data-gear/`, `hpo-gear/` and `model-gear/` | Ready workflow files, to be copied |
| `harness/cv/kit.py` (`CvKit`) | What KHAI adds to a file when it is compiled, and what it refuses |
| `harness/cv/handed_on.py` | What a file has to hand on (`deliver:`) |
| `harness/cv/roles.py` | Which data each step may read |
| `harness/cv/jobs.py` (`JobTask`) | `job:` on a card: writes `job.json`, reads the Job's answer |
| `scripts/` in `khai/skills/data-gear/route/`, `data-gear/train/`, `data-gear/keep-best/`, `hpo-gear/propose/` and `model-gear/ladder/` | The fixed rules of the steps, one file each: which way a failure goes, the rows of all rounds, the better model, the settings of a trial, the next precision and the copy that is taken. The step card names the function (`function: scripts/keep_best.py:keep_best`) |
| `harness/cv/rules.py` | The names by which KHAI knows these rules (`rule:` on a card), whatever skill they come from |
| `harness/cv/calibration.py`, `core/cv/comparison.py` | The data that an INT8 copy needs; which of two scores is better, and whether a target is met |
| `harness/cv/formats.py`, `contracts.py` | What is inside the values that steps hand on; the request and the answer of each Job |
| `harness/cv/methods.py`, `mining.py` | The methods of a plan and the servers that they call |

## The step cards

| Card | What it does | It can stop the loop with |
| --- | --- | --- |
| `data-gear/data/snapshot` | Freezes the folder of one role | |
| `data-gear/data/check_disjoint` | Proves that no two data sets share an image | |
| `data-gear/evaluate` | Scores a model on the proxy set, under `final:` on the test set | |
| `data-gear/analyze` | Finds where the model fails | |
| `data-gear/route` | Sends each failure to mining, to generation, or to [a step of the site](add-your-own.md#a-third-path-new-data-with-your-own-method) (a fixed rule) | `no_failures`, `needs_review` |
| `data-gear/review` | Says how many rows the round may mine at most ([an agent](agent-steps.md) looks at the failures) | |
| `data-gear/mine` | Picks rows of the mining pool that look like the failures | |
| `data-gear/generate` | Makes new images | |
| `data-gear/groups` | Hands the groups that the user has named to `data-gear/generate` (a fixed rule). Only for a plan that only makes images | |
| `data-gear/train/accumulate` | Adds the rows of this round to those of all rounds before (a fixed rule) | `no_data_left` |
| `data-gear/train/train` | Trains on these rows, always from the start model | |
| `data-gear/train/train_on_set` | Trains on a training set that the user has | |
| `data-gear/keep-best/check` | Does the start model reach the target already? (a fixed rule) | `target_met` |
| `data-gear/keep-best/keep` | Keeps the better model (a fixed rule) | `target_met`, `no_gain` |
| `hpo-gear/propose` | Gives the training settings of one trial (a fixed rule) | `no_settings_left` |
| `model-gear/ladder/pick` | Gives the precision of the next small copy (a fixed rule) | |
| `model-gear/quantize` | Makes a copy of a model at that precision, FP16 or INT8 | |
| `model-gear/export` | Writes a model as ONNX graphs | |
| `model-gear/compile` | Builds a TensorRT engine from each graph, on the type of GPU that the model will run on | |
| `model-gear/measure` | Measures how fast the engines are and how much memory they take, on the same type of GPU | |
| `model-gear/ladder/judge` | Takes the copy, goes on to the next precision, or stops (a fixed rule) | `target_met`, `no_fit` |

## The ready files

Of the skill `data-gear`, for the Data Gear:

| File | For a plan that | Steps to take out |
| --- | --- | --- |
| `workflow.yaml` | improves a model in rounds (the DEFT loop) | `review`, and the line in `mine` that reads it, when the plan has [no review](cv-workflow-plans.md#the-review-of-a-round); `generate` when the plan does not generate; `benchmark` and `final:` when it has no test set |
| `workflows/score-only.yaml` | only scores a model | |
| `workflows/gap-only.yaml` | only looks where a model fails | |
| `workflows/mining-only.yaml` | only picks rows for the user | `benchmark` when it has no test set |
| `workflows/train-only.yaml` | trains on a training set of the user | `benchmark` and `final:` when it has no test set |
| `workflows/generate-only.yaml` | only makes synthetic images of groups that the user has named | |

Of the skill `hpo-gear`, for a search after the Data Gear. In both, `benchmark` and `final:` go when the plan has no test set:

| File | For a plan whose Data Gear | What it goes on from |
| --- | --- | --- |
| `workflow.yaml` | was a DEFT loop | Its best model (`${gears.data.best}`) and the rows of all its rounds (`${gears.data.rows}`) |
| `workflows/training-set.yaml` | trained on the user's own training set | Its best model, and the same training set |

**A search is a loop, and one trial is one round:** `propose` gives the settings, `train` trains the start model with them,
`evaluate` scores the result, `keep` keeps the better model. The settings of a trial follow from the approved search and from
the number of the trial alone, never from the score of another trial. So trials can run side by side (`at_once`), some may
fail (`allow_failed`), and the same plan always has the same trials. A trial with the same settings, rows, epochs and GPUs as
a training of the Data Gear is not trained again.

Of the skill `model-gear`, for small copies of the best model: `workflow.yaml`. `benchmark` and `final:` go when the plan has
no test set.

**One copy is one round.** `pick` gives the precision, `quantize` makes the copy, `evaluate` scores it on the proxy set, and
beside that `export`, `compile` and `measure` build its engines and measure them. `judge` compares all of it with the target
and the limits of the plan:

| The copy | What happens |
| --- | --- |
| reaches the target and keeps every limit | It is taken, and the loop ends (`target_met`) |
| is accurate enough, but misses a limit on speed or memory | The next precision has its turn. After the last one the loop ends (`no_fit`) |
| is not accurate enough | The loop ends (`no_fit`): a lower precision would lose even more |

A limit on a number that nobody has measured counts as missed.

## What KHAI adds when a file is compiled

A card cannot know the approved model, the method's settings or the site. `CvKit` adds them, so the compiled file says
everything that a Job will be asked:

- **The model** with all its settings, for each Job that runs it. The file has these settings once; the steps point to
  them. A training has the ones on top that the user has agreed to for it (`hyperparameters`), such as a smaller batch
  size. They are no part of the Job's request: there the training program takes only settings that a search may change
  (`tunable_fields`). In a search they hold for every trial, and the settings of the trial itself are in the request.
- **What a trial is compared by**: the step that proposes settings gets the model with the settings that all trials share,
  so it never proposes a training that an earlier trial has had already.
- **The method** of the plan with all its settings (`params_from` on the card), and every other value that the Job
  decides with. The worker images decide nothing themselves. A module can have several approved methods: the ones that make
  an FP16 and an INT8 copy. Then another step gives the setting that chooses one (`ptq_${with.precision}`). The compile step
  allows only the values whose method the plan has, and the Job gets the settings of its own method alone.
- **How to open the model that is copied**: the quantize program does this itself, so its request has the model with its
  settings.
- **The servers.** A Job reaches only the servers that its method calls, and gets only their keys.
- **The test set** for the mining step, so no row that looks like a test image is picked.
- **What the router must know**: the kinds of failure of the model, and whether the file has a step that generates.
- **The last stage** (`final_benchmark`) for the scores under `final:`. Only these Jobs may open the test set.

It refuses:

- a step that the model cannot do, another method than the approved one, a method whose server is missing;
- a step that reads the failures of the other one, and settings that a search proposes but no training uses;
- a small copy of another model than the best one of the plan, an INT8 copy without data for its calibration, and an FP16
  copy with such data;
- a file that trains or copies but does not hand on the model that it keeps (`best`), or that scores another model on the
  test set;
- rows that are picked but neither trained on nor handed on;
- a file that does not hand on what a later gear of the plan reads: the rows for a search (`rows`), the score of the start
  model for small copies of it (`baseline`).

## Which data a step may read

These rules hold whatever a workflow file or an outside skill says (`roles.py`):

1. A folder of the plan enters through one `snapshot` step, which freezes it. So all steps read the same rows.
2. Each step reads the data of its own role. Nothing trains on the proxy set, and no model is scored on training rows.
   An INT8 copy is calibrated with the data set `calibration`, the mining pool or a training set, and with no other.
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
4. The answer is checked against the contract. A program may write `null` for an optional field that has no value; KHAI
   leaves such a field out. Every file that the Job lists is checked and saved in the file store. A data set is saved with
   the places of its files there, not with the places that the program saw. So the same rows are the same data set in every
   plan, and a plan that takes the place of another one does not train again.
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
| `khai.export.v1` | The ONNX graphs of a model, with what says how to feed them | `graphs` |
| `khai.engine-set` | The engine of each graph | `checkpoint` |
| `khai.measurement` | How fast these engines are, and how much memory they take | `checkpoint`, `holds` |
| `khai.deployable` | A small copy that meets everything, with all that belongs to it | `checkpoint`, `precision`, `evaluation` |
| `khai.fit-rungs` | Every copy so far, with its numbers and with what it misses | |
| `khai.model-usage` | What a step used of a model that it calls itself (requests, input and output tokens), in all and for each failure group (`by_group`, optional) | `calls`, `input_tokens` |

The first three are stored files. KHAI keeps the others as JSON, and checks them too when a program of another skill
wrote them.

The report adds up every output in the format `khai.model-usage` of the steps of a round: the tokens of the models that
the steps call themselves (the "step models", such as the gap analysis's VLM), beside the planning model's. Any step
can give one: name it in the outputs of its card (`model_usage: {format: khai.model-usage, from: result.…, required:
false}`). A try that an earlier plan did is not counted again.

## How it is tested

- `tests/harness/worker_image.py`: `khai-op` with a made-up model. It checks each request as strictly as the real one.
  `worker_copies.py` has its programs for small copies: they build and measure no real engine.
- `tests/harness/cv/test_cv_workflow_files.py`: every ready file from start to end, each way in which the loop stops, a
  worker without shared folders, two GPUs, and Jobs that fail.
- `tests/harness/cv/test_cv_plans_search.py`, `test_cv_plans_copies.py`: the ready files of a search and of the Model Gear
  from start to end, as part of whole plans.
- `tests/harness/cv/test_cv_model_files.py`, `test_cv_model_ladder.py`: what the Model Gear asks its Jobs for, what is refused
  in its file, and its two rules.
- `test_cv_kit.py`, `test_cv_roles.py`, `test_cv_job_task.py`, `test_deft_steps.py`, `test_cv_hpo_space.py`,
  `test_cv_hpo_propose.py`, `test_cv_formats.py`: every rule on this page.
- `tests/checks/test_deft_skills.py`, `test_gear_skills.py`: the skills say the same as the step cards and the files.
  `test_deft_review_script.py`: the script with which the agent of `data-gear/review` counts.
